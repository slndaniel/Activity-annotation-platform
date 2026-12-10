from unittest import mock

import mlflow
import pytest
from mlflow import MlflowClient
from sqlalchemy import insert

from src import retrain
from src.config import Settings
from src.constants import ACTIVITIES, CHAMPION_ALIAS, MODEL_NAME
from src.database import annotations
from src.ingest import read_window_metadata, register_windows
from src.retrain import load_annotated_windows, score
from src.split import DatasetSplit
from src.training import train_model

SPLIT = {"harth": DatasetSplit(seed=["S012"], pool=["S006"], test=["S015"]), "har70plus": DatasetSplit()}


@pytest.fixture
def platform(tmp_path, engine, tracking_dir, feature_windows, write_features):
    """
    The state of the platform before a retraining: HARTH feature files of a seed, a pool and a test subject, the pool
    windows (walking, running, sitting) registered, and version 1 as champion, trained on 5 s windows with purity 0.8.
    """
    features_dir = tmp_path / "features/window_5s/harth"
    write_features(features_dir, "S012", list(ACTIVITIES) * 20)
    write_features(features_dir, "S015", list(ACTIVITIES))
    write_features(features_dir, "S006", ["walking", "running", "sitting"])
    register_windows(engine, "harth", read_window_metadata(features_dir, SPLIT["harth"]))
    model = train_model(feature_windows("S012", list(ACTIVITIES) * 20), min_purity=0.0, n_estimators=10, n_jobs=1)
    mlflow.set_experiment("final-model")
    with mlflow.start_run():
        mlflow.log_params({"window_s": 5, "min_purity": 0.8})
        mlflow.xgboost.log_model(model, name="model", registered_model_name=MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, 1)
    return Settings(features_data_dir=tmp_path / "features", window_s=5, n_estimators=10, retrain_min_annotations=2)


def _annotate(engine):
    """The annotator relabels the first pool window as lying, accepts the second and cannot tell the third."""
    with engine.begin() as connection:
        connection.execute(
            insert(annotations),
            [
                {"window_id": 1, "annotator": "a", "decision": "relabel", "activity": "lying"},
                {"window_id": 2, "annotator": "a", "decision": "accept", "activity": "running"},
                {"window_id": 3, "annotator": "a", "decision": "cant_tell", "activity": None},
            ],
        )


def _champion_version() -> int:
    return int(MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS).version)


def test_load_annotated_windows_gives_the_features_with_the_activity_of_the_annotation(platform, engine):
    _annotate(engine)

    annotated = load_annotated_windows(engine, platform.features_data_dir, 5)

    assert annotated["activity"].to_list() == ["lying", "running"]
    assert annotated["purity"].to_list() == [1.0, 1.0]
    # The features are those of the window: the first window has the features of walking.
    assert annotated["gravity_mean_thigh_x"].to_list() == [0.0, 1.0]


def test_score_gives_the_macro_f1_of_every_test_set_and_their_mean(feature_windows):
    model = train_model(feature_windows("S012", list(ACTIVITIES) * 20), min_purity=0.0, n_estimators=10, n_jobs=1)
    always_walking = feature_windows("S015", list(ACTIVITIES)).with_columns(gravity_mean_thigh_x=0.0)
    always_walking = always_walking.with_columns(movement_energy_thigh_magnitude=0.0)

    scores = score(model, {"harth": feature_windows("S015", list(ACTIVITIES)), "other": always_walking})

    assert scores["harth_macro_f1"] == 1.0
    assert scores["other_macro_f1"] < 1.0
    assert scores["score"] == pytest.approx((1.0 + scores["other_macro_f1"]) / 2)


def test_retrain_waits_for_enough_new_annotations(platform, engine):
    _annotate(engine)

    outcome = retrain.retrain(engine, platform.model_copy(update={"retrain_min_annotations": 3}), SPLIT)

    assert outcome is None
    assert len(MlflowClient().search_model_versions(f"name='{MODEL_NAME}'")) == 1
    assert retrain.METRICS.get_sample_value("har_retrain_new_annotations") == 2


def test_retrain_promotes_a_candidate_that_scores_higher(platform, engine):
    _annotate(engine)

    with mock.patch.object(retrain, "score", side_effect=[{"score": 0.9}, {"score": 0.8}]):
        outcome = retrain.retrain(engine, platform, SPLIT)

    assert outcome is True
    assert _champion_version() == 2
    run = MlflowClient().get_run(MlflowClient().get_model_version(MODEL_NAME, "2").run_id)
    assert run.data.params["annotated_windows"] == "2"
    assert run.data.params["window_s"] == "5.0"
    assert (run.data.metrics["score"], run.data.metrics["champion_score"]) == (0.9, 0.8)
    assert retrain.METRICS.get_sample_value("har_retrain_score", {"model": "candidate", "metric": "score"}) == 0.9
    assert retrain.METRICS.get_sample_value("har_retrain_score", {"model": "champion", "metric": "score"}) == 0.8
    assert retrain.METRICS.get_sample_value("har_retrain_new_annotations") == 2
    # The same annotations do not trigger another retraining.
    assert retrain.retrain(engine, platform, SPLIT) is None


def test_retrain_keeps_the_champion_on_a_tie(platform, engine):
    _annotate(engine)

    with mock.patch.object(retrain, "score", side_effect=[{"score": 0.8}, {"score": 0.8}]):
        outcome = retrain.retrain(engine, platform, SPLIT)

    assert outcome is False
    assert _champion_version() == 1
    # The rejected candidate stays registered, so it can be compared or promoted by hand.
    assert int(MlflowClient().get_model_version(MODEL_NAME, "2").version) == 2


def test_retrain_without_annotations_trains_on_the_seed_windows(platform, engine):
    outcome = retrain.retrain(engine, platform.model_copy(update={"retrain_min_annotations": 0}), SPLIT)

    # The candidate learns the seed windows as well as the champion did: a tie, so no promotion.
    assert outcome is False
    assert _champion_version() == 1


def test_main_retrains_with_the_settings(monkeypatch, tmp_path):
    split_file = tmp_path / "split.yaml"
    split_file.write_text("harth:\n  seed: [S012]\n")
    settings = Settings(split_file=split_file, mlflow_tracking_uri=f"sqlite:///{tmp_path.as_posix()}/mlflow.db")
    monkeypatch.setattr(retrain, "get_settings", lambda: settings)

    with (
        mock.patch.object(retrain, "retrain") as retrain_mock,
        mock.patch.object(retrain, "push_metrics") as push_mock,
    ):
        retrain.main()

    assert retrain_mock.call_args.args[1:] == (settings, {"harth": DatasetSplit(seed=["S012"])})
    push_mock.assert_called_once_with(None, "retrain", retrain.METRICS)
