"""
Trains the activity classifier on the seed subjects of HARTH in two stages.

1. The window experiment chooses the window length and purity threshold with leave-one-subject-out
   cross-validation: every seed subject is predicted by a model trained on the other seed subjects only.
2. The final model is trained on all seed subjects with the best combination, evaluated on the test subjects and
   registered in MLflow as the champion.
"""

import argparse
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import product, repeat
from multiprocessing import get_context
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.config import get_settings
from src.constants import (
    ACTIVITIES,
    ACTIVITY_COLUMN,
    CHAMPION_ALIAS,
    MODEL_NAME,
    PREDICTED_COLUMN,
    PURITY_COLUMN,
    PURITY_THRESHOLDS,
    START_COLUMN,
    SUBJECT_COLUMN,
    WINDOW_LENGTHS_S,
)
from src.features import get_feature_columns, get_features_dir
from src.split import DatasetSplit, load_split

logger = logging.getLogger(__name__)

# the number of trees comes from the settings
MODEL_PARAMS = {"max_depth": 6, "learning_rate": 0.1, "max_bin": 64}


def load_windows(features_dir: Path, subjects: list[str]) -> pl.DataFrame:
    """The labelled windows of the given subjects."""
    windows = pl.concat([pl.read_parquet(features_dir / f"{subject}.parquet") for subject in subjects])
    return windows.filter(pl.col(ACTIVITY_COLUMN).is_not_null())


def train_model(windows: pl.DataFrame, min_purity: float, n_estimators: int, n_jobs: int) -> XGBClassifier:
    """
    Trains on the windows with a purity of at least min_purity. Every activity gets the same total weight, so the
    model does not favour the common activities (sitting) over the rare ones (stairs).

    Raises ValueError if an activity has no training windows, since XGBoost then cannot learn all activities.
    """
    training = windows.filter(pl.col(PURITY_COLUMN) >= min_purity)
    # The physical value of an Enum is the position of the activity in ACTIVITIES, which XGBoost uses as class.
    labels = training[ACTIVITY_COLUMN].to_physical().to_numpy()
    missing = [activity for code, activity in enumerate(ACTIVITIES) if code not in labels]
    if missing:
        raise ValueError(f"There are no training windows of {missing}.")

    model = XGBClassifier(n_estimators=n_estimators, n_jobs=n_jobs, **MODEL_PARAMS)
    features = training.select(get_feature_columns(training.columns))
    model.fit(features, labels, sample_weight=compute_sample_weight("balanced", labels))
    return model


def predict(model: XGBClassifier, windows: pl.DataFrame) -> pl.DataFrame:
    """returns the subject, start and true activity of each window with the predicted activity."""
    codes = model.predict(windows.select(get_feature_columns(windows.columns)))
    predicted = pl.Series(PREDICTED_COLUMN, np.asarray(ACTIVITIES)[codes], dtype=pl.Enum(ACTIVITIES))
    return windows.select(SUBJECT_COLUMN, START_COLUMN, ACTIVITY_COLUMN).with_columns(predicted)


def evaluate(predictions: pl.DataFrame) -> dict[str, float]:
    """
    The macro F1 score (the average F1 score of the activities, each counting equally), the accuracy and the F1 score of
    every activity (0 for an activity that is neither present nor predicted).
    """
    true = predictions[ACTIVITY_COLUMN].to_physical().to_numpy()
    predicted = predictions[PREDICTED_COLUMN].to_physical().to_numpy()
    per_activity = f1_score(true, predicted, labels=range(len(ACTIVITIES)), average=None, zero_division=0)
    return {
        # Only over the activities that occur. HAR70+ has no running or cycling: one window wrongly predicted as cycling
        # would otherwise add an F1 score of 0 for cycling and lower the macro F1 score by a sixth.
        "macro_f1": float(f1_score(true, predicted, labels=np.unique(true), average="macro")),
        "accuracy": float(accuracy_score(true, predicted)),
        **{f"f1_{activity}": float(score) for activity, score in zip(ACTIVITIES, per_activity, strict=True)},
    }


def get_confusion_matrix(predictions: pl.DataFrame) -> pl.DataFrame:
    """The number of windows of each true activity (rows) that got each predicted activity (columns)."""
    matrix = confusion_matrix(
        predictions[ACTIVITY_COLUMN].to_physical().to_numpy(),
        predictions[PREDICTED_COLUMN].to_physical().to_numpy(),
        labels=range(len(ACTIVITIES)),
    )
    return pl.DataFrame(matrix, schema=list(ACTIVITIES), orient="row").insert_column(
        0, pl.Series(ACTIVITY_COLUMN, ACTIVITIES)
    )


def _predict_held_out_subject(
    features_dir: Path, subjects: list[str], held_out: str, min_purity: float, n_estimators: int, n_jobs: int
) -> pl.DataFrame:
    """One fold: trains on all subjects except held_out and predicts all labelled windows of held_out."""
    training = load_windows(features_dir, [subject for subject in subjects if subject != held_out])
    model = train_model(training, min_purity, n_estimators, n_jobs)
    return predict(model, load_windows(features_dir, [held_out]))


def cross_validate(
    features_dir: Path, subjects: list[str], min_purity: float, n_estimators: int, num_workers: int
) -> pl.DataFrame:
    """
    Leave-one-subject-out cross-validation: predicts every subject with a model trained on the other subjects, so the
    score shows how well the model works for a new person. The folds run in parallel, one per process, and the CPU
    cores are divided over the processes.
    """
    n_jobs = max(1, (os.cpu_count() or 1) // num_workers)
    with ProcessPoolExecutor(num_workers, mp_context=get_context("spawn")) as pool:
        folds = pool.map(
            _predict_held_out_subject,
            repeat(features_dir),
            repeat(subjects),
            subjects,
            repeat(min_purity),
            repeat(n_estimators),
            repeat(n_jobs),
        )
        return pl.concat(folds)


def run_window_experiment(
    features_data_dir: Path, subjects: list[str], n_estimators: int, num_workers: int
) -> dict[str, float]:
    """
    Cross-validates every combination of window length and purity threshold on the given HARTH subjects, logs each
    as a run in MLflow and returns the parameters and scores of the combination with the highest macro F1 score.
    """
    mlflow.set_experiment("window-experiment")
    results = []
    for window_s, min_purity in product(WINDOW_LENGTHS_S, PURITY_THRESHOLDS):
        features_dir = get_features_dir(features_data_dir, window_s, "harth")
        with mlflow.start_run(run_name=f"window_{window_s}s_purity_{min_purity}"):
            predictions = cross_validate(features_dir, subjects, min_purity, n_estimators, num_workers)
            metrics = evaluate(predictions)
            mlflow.log_params({"window_s": window_s, "min_purity": min_purity, "n_estimators": n_estimators})
            mlflow.log_params(MODEL_PARAMS | {"subjects": ",".join(subjects)})
            mlflow.log_metrics(metrics)
            mlflow.log_text(get_confusion_matrix(predictions).write_csv(), "confusion_matrix.csv")
        logger.info(f"{window_s} s windows, purity >= {min_purity}: macro F1 {metrics['macro_f1']:.3f}")
        results.append({"window_s": window_s, "min_purity": min_purity, **metrics})
    return max(results, key=lambda result: result["macro_f1"])


def _log_evaluation(prefix: str, predictions: pl.DataFrame):
    """Logs the scores and confusion matrix of predictions in the active MLflow run, with prefix in their names."""
    mlflow.log_metrics({f"{prefix}_{name}": value for name, value in evaluate(predictions).items()})
    mlflow.log_text(get_confusion_matrix(predictions).write_csv(), f"{prefix}_confusion_matrix.csv")


def train_final_model(
    features_data_dir: Path, split: dict[str, DatasetSplit], window_s: float, min_purity: float, n_estimators: int
) -> int:
    """
    Trains the model on all HARTH seed subjects, evaluates it on the HARTH test subjects and on all HAR70+ subjects
    (older adults, whom the model has never seen), registers it in MLflow as the champion and returns its version.
    """
    mlflow.set_experiment("final-model")
    harth_dir = get_features_dir(features_data_dir, window_s, "harth")
    har70plus_dir = get_features_dir(features_data_dir, window_s, "har70plus")
    with mlflow.start_run(run_name=f"window_{window_s}s_purity_{min_purity}"):
        training = load_windows(harth_dir, split["harth"].seed)
        model = train_model(training, min_purity, n_estimators, n_jobs=os.cpu_count() or 1)
        mlflow.log_params({"window_s": window_s, "min_purity": min_purity, "n_estimators": n_estimators})
        mlflow.log_params(MODEL_PARAMS | {"subjects": ",".join(split["harth"].seed)})

        _log_evaluation("test", predict(model, load_windows(harth_dir, split["harth"].test)))
        har70plus_subjects = sorted(path.stem for path in har70plus_dir.glob("*.parquet"))
        _log_evaluation("har70plus", predict(model, load_windows(har70plus_dir, har70plus_subjects)))

        # The input example records the feature names and types, so a request with wrong columns is rejected.
        input_example = training.select(get_feature_columns(training.columns)).head(5).to_pandas()
        model_info = mlflow.xgboost.log_model(
            model, name="model", input_example=input_example, registered_model_name=MODEL_NAME
        )
    version = model_info.registered_model_version
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
    return version


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-purity",
        type=float,
        help="skip the window experiment: train on windows of HAR_WINDOW_S seconds with this purity threshold",
    )
    args = parser.parse_args()
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    split = load_split(settings.split_file)
    if args.min_purity is None:
        best = run_window_experiment(
            settings.features_data_dir, split["harth"].seed, settings.n_estimators, settings.num_workers
        )
        logger.info(f"Best: {best['window_s']} s windows, purity >= {best['min_purity']}, F1 {best['macro_f1']:.3f}")
        window_s, min_purity = best["window_s"], best["min_purity"]
    else:
        window_s, min_purity = settings.window_s, args.min_purity
    version = train_final_model(settings.features_data_dir, split, window_s, min_purity, settings.n_estimators)
    logger.info(f"Registered version {version} of {MODEL_NAME} as {CHAMPION_ALIAS}.")


if __name__ == "__main__":
    main()
