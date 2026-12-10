"""
Batch pre-labelling: the champion model predicts every registered window, and the predictions are stored with the
model version and the probability of every activity, so the annotators see a suggestion and the most uncertain windows
can be annotated first.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
from mlflow import MlflowClient
from prometheus_client import CollectorRegistry, Gauge
from sqlalchemy import Engine, create_engine, exists, insert, select
from xgboost import XGBClassifier

from src.config import get_settings
from src.constants import ACTIVITIES, CHAMPION_ALIAS, DATASETS, MODEL_NAME, START_COLUMN, SUBJECT_COLUMN
from src.database import annotations, get_window_ids, predictions, windows
from src.features import get_feature_columns, get_features_dir
from src.monitoring import population_stability_index, push_metrics

logger = logging.getLogger(__name__)
METRICS = CollectorRegistry()
WINDOWS_LEFT = Gauge("har_pool_windows_left", "Pool windows that nobody annotated yet.", ["dataset"], registry=METRICS)
CONFIDENCE = Gauge(
    "har_pool_confidence_mean",
    "Mean confidence of the champion on the pool windows left.",
    ["dataset"],
    registry=METRICS,
)
DRIFT = Gauge(
    "har_prediction_drift_psi",
    "Population stability index of the activities that the champion predicts on the windows left, against the seed.",
    ["dataset"],
    registry=METRICS,
)


@dataclass(frozen=True)
class Champion:
    """The model that the champion alias points to and its version."""

    model: XGBClassifier
    version: int


def load_champion(window_s: float, current: Champion | None = None) -> Champion:
    """
    Loads the champion from the MLflow model registry, or returns current when the alias still points to its version.
    Raises ValueError when it was trained on windows of another length than window_s: its features would be computed
    differently, and its predictions silently wrong.
    """
    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    if current is not None and current.version == int(version.version):
        return current
    champion_window_s = float(client.get_run(version.run_id).data.params["window_s"])
    if champion_window_s != window_s:
        raise ValueError(f"The champion uses {champion_window_s:g} s windows, the platform {window_s:g} s.")
    # Load this exact version: the alias could move to a newer version in the meantime.
    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}/{version.version}")
    return Champion(model, int(version.version))


def predict_probabilities(model: XGBClassifier, features: pl.DataFrame) -> pl.DataFrame:
    """Per window: the predicted activity, its probability and the probability of every activity."""
    probabilities = model.predict_proba(features.select(get_feature_columns(features.columns))).astype(float)
    return pl.DataFrame(
        {
            "predicted": np.asarray(ACTIVITIES)[probabilities.argmax(axis=1)],
            "confidence": probabilities.max(axis=1),
            "probabilities": [dict(zip(ACTIVITIES, row.round(4).tolist(), strict=True)) for row in probabilities],
        }
    )


def prelabel_dataset(engine: Engine, champion: Champion, features_dir: Path, dataset: str) -> int:
    """
    Predicts the registered windows of the dataset that the champion has not predicted yet and stores the predictions,
    in one transaction. Returns the number of new predictions.
    """
    with engine.begin() as connection:
        done = select(predictions.c.window_id).where(predictions.c.model_version == champion.version)
        todo = get_window_ids(connection, dataset).filter(
            ~pl.col("window_id").is_in(connection.execute(done).scalars().all())
        )
        if todo.is_empty():
            return 0
        subjects = todo[SUBJECT_COLUMN].unique().sort()
        features = pl.concat([pl.read_parquet(features_dir / f"{subject}.parquet") for subject in subjects])
        todo = todo.join(features, on=[SUBJECT_COLUMN, START_COLUMN])

        rows = pl.concat(
            [todo.select("window_id"), predict_probabilities(champion.model, todo)], how="horizontal"
        ).with_columns(model_version=pl.lit(champion.version))
        connection.execute(insert(predictions), rows.to_dicts())
    return rows.height


def measure_pools(engine: Engine, version: int):
    """
    Sets the metrics of the pool windows left to annotate of every dataset, from the predictions of the model version:
    their number, their mean confidence, and the drift of their predicted activities away from those on the seed windows
    of HARTH, the population that the first champion was trained on. Annotated windows are left out: the model may have
    been trained on them, which would make it look more confident than it is on the rest.
    """
    is_annotated = exists().where(annotations.c.window_id == windows.c.window_id)
    query = (
        select(windows.c.dataset, windows.c.split, predictions.c.predicted, predictions.c.confidence, is_annotated)
        .join(predictions, predictions.c.window_id == windows.c.window_id)
        .where(predictions.c.model_version == version)
    )
    with engine.connect() as connection:
        schema = ["dataset", "split", "predicted", "confidence", "annotated"]
        rows = pl.DataFrame(connection.execute(query).all(), schema=schema, orient="row")
    seed = rows.filter(pl.col("dataset") == "harth", pl.col("split") == "seed")["predicted"]
    for dataset in DATASETS:
        pool = rows.filter(pl.col("dataset") == dataset, pl.col("split") == "pool", ~pl.col("annotated"))
        if not pool.is_empty():
            WINDOWS_LEFT.labels(dataset).set(pool.height)
            CONFIDENCE.labels(dataset).set(pool["confidence"].mean())
            DRIFT.labels(dataset).set(population_stability_index(seed, pool["predicted"]))


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    champion = load_champion(settings.window_s)
    engine = create_engine(settings.database_url)
    for dataset in DATASETS:
        features_dir = get_features_dir(settings.features_data_dir, settings.window_s, dataset)
        count = prelabel_dataset(engine, champion, features_dir, dataset)
        logger.info(f"Stored {count} predictions of model version {champion.version} for {dataset}.")

    measure_pools(engine, champion.version)
    push_metrics(settings.pushgateway_url, "prelabel", METRICS)


if __name__ == "__main__":
    main()
