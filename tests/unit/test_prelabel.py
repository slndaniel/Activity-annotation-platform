from pathlib import Path
from unittest import mock

import mlflow
import polars as pl
import pytest
from mlflow import MlflowClient
from sqlalchemy import insert, select

from src import prelabel
from src.config import Settings
from src.constants import ACTIVITIES, CHAMPION_ALIAS, MODEL_NAME
from src.database import annotations, predictions
from src.ingest import read_window_metadata, register_windows
from src.monitoring import population_stability_index
from src.prelabel import Champion, load_champion, measure_pools, predict_probabilities, prelabel_dataset
from src.split import DatasetSplit
from src.training import train_model


@pytest.fixture
def model(feature_windows):
    """A small model that predicts the activities of feature_windows perfectly."""
    return train_model(feature_windows("S012", list(ACTIVITIES) * 20), min_purity=0.0, n_estimators=10, n_jobs=1)


def _stored_predictions(engine) -> pl.DataFrame:
    with engine.connect() as connection:
        return pl.DataFrame([row._asdict() for row in connection.execute(select(predictions))])


@pytest.fixture
def registered(tracking_dir, model):
    """Two registered versions of the model: version 1 trained on 2 s windows, version 2 on 5 s windows."""
    for window_s in [2, 5]:
        with mlflow.start_run():
            mlflow.log_param("window_s", window_s)
            mlflow.xgboost.log_model(model, name="model", registered_model_name=MODEL_NAME)


def test_load_champion_loads_the_model_the_alias_points_to(registered, feature_windows):
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, 2)

    champion = load_champion(window_s=5)

    assert champion.version == 2
    predicted = predict_probabilities(champion.model, feature_windows("S013", ["running"]))
    assert predicted["predicted"].to_list() == ["running"]


def test_load_champion_loads_only_when_the_alias_points_to_another_version(registered):
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, 2)
    outdated = Champion(model=None, version=1)

    champion = load_champion(window_s=5, current=outdated)

    assert champion.version == 2
    assert load_champion(window_s=5, current=champion) is champion


def test_load_champion_refuses_a_champion_with_another_window_length(registered):
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, 1)

    with pytest.raises(ValueError, match="2 s windows, the platform 5 s"):
        load_champion(window_s=5)


def test_predict_probabilities_gives_the_most_likely_activity_and_its_probability(model, feature_windows):
    predicted = predict_probabilities(model, feature_windows("S013", ["walking", "cycling"]))

    assert predicted["predicted"].to_list() == ["walking", "cycling"]
    first = predicted.row(0, named=True)
    assert set(first["probabilities"]) == set(ACTIVITIES)
    assert sum(first["probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert first["confidence"] == pytest.approx(first["probabilities"]["walking"], abs=1e-4)


def test_prelabel_dataset_stores_a_prediction_for_every_window(engine, tmp_path, write_features, model):
    split = DatasetSplit(seed=["S012"], pool=["S006"])
    write_features(tmp_path, "S012", ["walking", "sitting"])
    write_features(tmp_path, "S006", ["lying", "cycling", None])
    register_windows(engine, "harth", read_window_metadata(tmp_path, split))

    count = prelabel_dataset(engine, Champion(model, 1), tmp_path, "harth")

    stored = _stored_predictions(engine).sort("window_id")
    assert count == 5
    assert stored["model_version"].to_list() == [1] * 5
    assert stored["predicted"].to_list() == ["lying", "cycling", "walking", "walking", "sitting"]


def test_prelabel_dataset_predicts_each_window_once_per_model_version(engine, tmp_path, write_features, model):
    write_features(tmp_path, "S012", ["walking", "sitting"])
    register_windows(engine, "harth", read_window_metadata(tmp_path, DatasetSplit(seed=["S012"])))
    prelabel_dataset(engine, Champion(model, 1), tmp_path, "harth")

    assert prelabel_dataset(engine, Champion(model, 1), tmp_path, "harth") == 0
    assert prelabel_dataset(engine, Champion(model, 2), tmp_path, "harth") == 2
    assert _stored_predictions(engine).height == 4


def test_measure_pools_sets_the_metrics_of_the_pool_of_every_dataset(engine, tmp_path, write_features, model):
    write_features(tmp_path, "S006", ["lying", "cycling", None])
    write_features(tmp_path, "S012", ["walking", "sitting"])
    register_windows(engine, "harth", read_window_metadata(tmp_path, DatasetSplit(seed=["S012"], pool=["S006"])))
    prelabel_dataset(engine, Champion(model, 1), tmp_path, "harth")
    with engine.begin() as connection:
        connection.execute(insert(annotations), {"window_id": 1, "annotator": "a", "decision": "cant_tell"})

    measure_pools(engine, version=1)

    pool = _stored_predictions(engine).filter(pl.col("window_id").is_between(2, 3))
    expected_drift = population_stability_index(pl.Series(["walking", "sitting"]), pool["predicted"])
    assert prelabel.METRICS.get_sample_value("har_pool_windows_left", {"dataset": "harth"}) == 2
    assert prelabel.METRICS.get_sample_value("har_pool_confidence_mean", {"dataset": "harth"}) == pytest.approx(
        pool["confidence"].mean()
    )
    assert prelabel.METRICS.get_sample_value("har_prediction_drift_psi", {"dataset": "harth"}) == pytest.approx(
        expected_drift
    )
    # HAR70+ has no windows: no metrics rather than misleading zeros.
    assert prelabel.METRICS.get_sample_value("har_pool_windows_left", {"dataset": "har70plus"}) is None


def test_main_prelabels_every_dataset_with_the_champion(monkeypatch, tmp_path, model):
    settings = Settings(
        features_data_dir=Path("features"),
        window_s=5,
        mlflow_tracking_uri=f"sqlite:///{tmp_path.as_posix()}/mlflow.db",
        database_url=f"sqlite:///{tmp_path.as_posix()}/annotations.db",
    )
    monkeypatch.setattr(prelabel, "get_settings", lambda: settings)
    champion = Champion(model, 3)

    with (
        mock.patch.object(prelabel, "load_champion", return_value=champion),
        mock.patch.object(prelabel, "prelabel_dataset", return_value=0) as prelabel_mock,
        mock.patch.object(prelabel, "measure_pools") as measure_mock,
        mock.patch.object(prelabel, "push_metrics") as push_mock,
    ):
        prelabel.main()

    assert [call.args[1:] for call in prelabel_mock.call_args_list] == [
        (champion, Path("features/window_5s/harth"), "harth"),
        (champion, Path("features/window_5s/har70plus"), "har70plus"),
    ]
    assert measure_mock.call_args.args[1] == 3
    push_mock.assert_called_once_with(None, "prelabel", prelabel.METRICS)
