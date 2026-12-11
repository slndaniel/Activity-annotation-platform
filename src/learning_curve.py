"""
The learning-curve experiment: how much do annotations of older adults improve the model, and does uncertainty sampling
need fewer of them than random sampling?

It replays the annotation loop of the platform in memory, without the API and the database, so it is fast and
repeatable. Every round trains a model on the HARTH seed windows plus the windows annotated so far, scores it on the
test sets, and lets the simulated annotator annotate the next batch of HAR70+ pool windows that the strategy chooses.
The scores of every round go to MLflow (experiment "learning-curve", one run per strategy) and the curves to
reports/learning_curve_noise_<noise>.png.
"""

import argparse
import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import polars as pl

from src.annotator import CANT_TELL_PURITY
from src.config import get_settings
from src.constants import ACTIVITIES, ACTIVITY_COLUMN, PURITY_COLUMN
from src.features import get_features_dir
from src.prelabel import predict_probabilities
from src.retrain import score
from src.split import load_split
from src.training import load_windows, train_model

logger = logging.getLogger(__name__)

STRATEGIES = ("uncertainty", "random")


def choose(model, pool: pl.DataFrame, strategy: str, batch_size: int, rng: np.random.Generator) -> np.ndarray:
    """The positions in the pool of the next windows to annotate: the least confident first, or random ones."""
    if strategy == "uncertainty":
        return np.argsort(predict_probabilities(model, pool)["confidence"].to_numpy())[:batch_size]
    return rng.choice(pool.height, size=min(batch_size, pool.height), replace=False)


def annotate(windows: pl.DataFrame, noise: float, rng: np.random.Generator) -> pl.DataFrame:
    """
    The windows that the simulated annotator labels, as in src/annotator.py: a window with a purity below
    CANT_TELL_PURITY is a "can't tell" and gets no label. With probability noise, the annotator makes a mistake and
    gives a random other activity. Annotated windows get purity 1, as in retraining.
    """
    labelled = windows.filter(pl.col(PURITY_COLUMN) >= CANT_TELL_PURITY)
    codes = labelled[ACTIVITY_COLUMN].to_physical().to_numpy()
    mistakes = rng.random(len(codes)) < noise
    # Adding 1 to 6 (modulo 7) always gives another activity.
    codes = np.where(mistakes, (codes + rng.integers(1, len(ACTIVITIES), len(codes))) % len(ACTIVITIES), codes)
    activities = pl.Series(ACTIVITY_COLUMN, np.asarray(ACTIVITIES)[codes], dtype=pl.Enum(ACTIVITIES))
    return labelled.with_columns(activities, purity=1.0)


def run_learning_curve(
    seed: pl.DataFrame,
    pool: pl.DataFrame,
    test_sets: dict[str, pl.DataFrame],
    strategy: str,
    batch_size: int,
    rounds: int,
    min_purity: float,
    n_estimators: int,
    noise: float = 0.0,
    random_seed: int = 0,
) -> list[dict[str, float]]:
    """
    Trains, scores and annotates batch_size pool windows, rounds times, and scores once more at the end. Returns the
    scores after every round with the number of windows shown to the annotator before it ("can't tell" included, as it
    costs the annotator the same time), and logs them in the active MLflow run with that number as step.
    """
    rng = np.random.default_rng(random_seed)
    annotated, shown, results = seed.clear(), 0, []
    while True:
        model = train_model(pl.concat([seed, annotated]), min_purity, n_estimators, n_jobs=os.cpu_count() or 1)
        scores = score(model, test_sets)
        mlflow.log_metrics(scores, step=shown)
        logger.info(f"{strategy}, {shown} annotations: " + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
        results.append({"annotations": shown, **scores})
        if len(results) > rounds or pool.is_empty():
            return results
        is_chosen = np.zeros(pool.height, dtype=bool)
        is_chosen[choose(model, pool, strategy, batch_size, rng)] = True
        annotated = pl.concat([annotated, annotate(pool.filter(is_chosen), noise, rng).select(seed.columns)])
        pool, shown = pool.filter(~is_chosen), shown + int(is_chosen.sum())


def plot(curves: dict[str, list[dict[str, float]]], path: Path):
    """Draws the macro F1 score on both test sets against the number of annotations, one colour per strategy."""
    figure, axes = plt.subplots(figsize=(8, 4.5))
    for colour, (strategy, results) in enumerate(curves.items()):
        annotations = [result["annotations"] for result in results]
        for test_set, style in (("har70plus", "-"), ("harth", "--")):
            scores = [result[f"{test_set}_macro_f1"] for result in results]
            axes.plot(annotations, scores, style, color=f"C{colour}", marker=".", label=f"{strategy}: {test_set} test")
    axes.set(xlabel="Annotated HAR70+ pool windows", ylabel="Macro F1", title="Learning curve")
    axes.grid(alpha=0.3)
    axes.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    # 100 is the number of new annotations at which the platform retrains.
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--noise", type=float, default=0.0, help="share of the annotations that are wrong")
    # The purity threshold that the window experiment chose for the seed windows.
    parser.add_argument("--min-purity", type=float, default=0.8)
    parser.add_argument("--random-seed", type=int, default=0)
    args = parser.parse_args()
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    split = load_split(settings.split_file)

    def windows(dataset: str, subjects: list[str]) -> pl.DataFrame:
        return load_windows(get_features_dir(settings.features_data_dir, settings.window_s, dataset), subjects)

    seed, pool = windows("harth", split["harth"].seed), windows("har70plus", split["har70plus"].pool)
    test_sets = {dataset: windows(dataset, sets.test) for dataset, sets in split.items() if sets.test}
    mlflow.set_experiment("learning-curve")
    curves = {}
    for strategy in args.strategies:
        with mlflow.start_run(run_name=f"{strategy}_noise_{args.noise}"):
            mlflow.log_params(vars(args) | {"strategy": strategy, "n_estimators": settings.n_estimators})
            curves[strategy] = run_learning_curve(
                seed,
                pool,
                test_sets,
                strategy,
                args.batch_size,
                args.rounds,
                args.min_purity,
                settings.n_estimators,
                args.noise,
                args.random_seed,
            )
    plot(curves, Path(f"reports/learning_curve_noise_{args.noise}.png"))


if __name__ == "__main__":
    main()
