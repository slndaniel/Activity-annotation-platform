"""
Retraining with a promotion gate. Once enough new windows have been annotated, a candidate model is trained on the
seed windows plus all previously used and to be annotated windows.
The candidate and the champion are scored on the same test windows, and the candidate only becomes the champion
when it scores higher. Every candidate is registered in MLflow.
"""

import logging
import os
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow import MlflowClient
from prometheus_client import CollectorRegistry, Gauge
from sqlalchemy import Engine, create_engine
from xgboost import XGBClassifier

from src.config import Settings, get_settings
from src.constants import (
    ACTIVITY_COLUMN,
    CHAMPION_ALIAS,
    DATASETS,
    MODEL_NAME,
    PURITY_COLUMN,
    START_COLUMN,
    SUBJECT_COLUMN,
)
from src.database import get_annotated_windows
from src.features import get_feature_columns, get_features_dir
from src.monitoring import push_metrics
from src.prelabel import load_champion
from src.split import DatasetSplit, load_split
from src.training import MODEL_PARAMS, evaluate, load_windows, predict, train_model

logger = logging.getLogger(__name__)

EXPERIMENT = "retrain"
METRICS = CollectorRegistry()
NEW_ANNOTATIONS = Gauge(
    "har_retrain_new_annotations",
    "Annotated windows that no retraining had used at the latest check.",
    registry=METRICS,
)
SCORES = Gauge(
    "har_retrain_score",
    "Scores of the latest candidate and of the champion then.",
    ["model", "metric"],
    registry=METRICS,
)


def load_annotated_windows(engine: Engine, features_data_dir: Path, window_s: float) -> pl.DataFrame:
    """
    The feature windows of every accepted or relabelled window of all datasets, with the activity of the annotation.
    A human confirmed the activity, so the purity is set to 1.
    """
    frames = []
    for dataset in DATASETS:
        with engine.connect() as connection:
            labels = get_annotated_windows(connection, dataset).select(SUBJECT_COLUMN, START_COLUMN, ACTIVITY_COLUMN)
        features_dir = get_features_dir(features_data_dir, window_s, dataset)
        for subject in labels[SUBJECT_COLUMN].unique().sort():
            features = pl.read_parquet(features_dir / f"{subject}.parquet").drop(ACTIVITY_COLUMN, PURITY_COLUMN)
            frames.append(features.join(labels, on=[SUBJECT_COLUMN, START_COLUMN]).with_columns(purity=1.0))
    return pl.concat(frames) if frames else pl.DataFrame()


def get_trained_count(client: MlflowClient) -> int:
    """The number of annotated windows that the latest retraining used, 0 before the first one."""
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return 0
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"], max_results=1)
    return int(runs[0].data.params["annotated_windows"]) if runs else 0


def score(model: XGBClassifier, test_sets: dict[str, pl.DataFrame]) -> dict[str, float]:
    """The macro F1 score on every test set, and their mean as the score, so every population counts equally."""
    scores = {f"{name}_macro_f1": evaluate(predict(model, windows))["macro_f1"] for name, windows in test_sets.items()}
    return scores | {"score": float(np.mean(list(scores.values())))}


def retrain(engine: Engine, settings: Settings, split: dict[str, DatasetSplit]) -> bool | None:
    """
    Trains and registers a candidate when enough new windows have been annotated, and promotes it when it beats the
    champion on the test windows. Returns whether it was promoted, or None when there was nothing to retrain on.
    """
    client = MlflowClient()
    champion = load_champion(settings.window_s)
    champion_run = client.get_run(client.get_model_version(MODEL_NAME, str(champion.version)).run_id)
    min_purity = float(champion_run.data.params["min_purity"])

    annotated = load_annotated_windows(engine, settings.features_data_dir, settings.window_s)
    new = annotated.height - get_trained_count(client)
    NEW_ANNOTATIONS.set(new)
    if new < settings.retrain_min_annotations:
        logger.info(f"{new} new annotated windows, retraining waits for {settings.retrain_min_annotations}.")
        return None

    seed = load_windows(get_features_dir(settings.features_data_dir, settings.window_s, "harth"), split["harth"].seed)
    training = seed if annotated.is_empty() else pl.concat([seed, annotated.select(seed.columns)])
    candidate = train_model(training, min_purity, settings.n_estimators, n_jobs=os.cpu_count() or 1)
    test_sets = {
        dataset: load_windows(get_features_dir(settings.features_data_dir, settings.window_s, dataset), sets.test)
        for dataset, sets in split.items()
        if sets.test
    }
    candidate_scores, champion_scores = score(candidate, test_sets), score(champion.model, test_sets)
    promoted = candidate_scores["score"] > champion_scores["score"]
    for name, value in candidate_scores.items():
        SCORES.labels("candidate", name).set(value)
        SCORES.labels("champion", name).set(champion_scores[name])

    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.log_params(
            {"window_s": settings.window_s, "min_purity": min_purity, "n_estimators": settings.n_estimators}
        )
        mlflow.log_params(MODEL_PARAMS | {"annotated_windows": annotated.height, "champion_version": champion.version})
        mlflow.log_metrics(candidate_scores | {f"champion_{name}": value for name, value in champion_scores.items()})
        mlflow.set_tag("promoted", promoted)
        input_example = training.select(get_feature_columns(training.columns)).head(5).to_pandas()
        info = mlflow.xgboost.log_model(
            candidate, name="model", input_example=input_example, registered_model_name=MODEL_NAME
        )
    if promoted:
        client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, info.registered_model_version)
    logger.info(
        f"Version {info.registered_model_version} scores {candidate_scores['score']:.3f}, champion version "
        f"{champion.version} {champion_scores['score']:.3f}: {'promoted' if promoted else 'not promoted'}."
    )
    return promoted


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    retrain(create_engine(settings.database_url), settings, load_split(settings.split_file))
    push_metrics(settings.pushgateway_url, "retrain", METRICS)


if __name__ == "__main__":
    main()
