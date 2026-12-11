from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import mlflow
import polars as pl
import pytest
from mlflow import MlflowClient

from src import training
from src.config import Settings
from src.constants import ACTIVITIES, CHAMPION_ALIAS, MODEL_NAME
from src.split import DatasetSplit
from src.training import (
    _predict_held_out_subject,
    cross_validate,
    evaluate,
    get_confusion_matrix,
    load_windows,
    predict,
    run_window_experiment,
    train_final_model,
    train_model,
)

# Every activity 20 times: XGBoost needs enough windows per activity to split them off.
ALL_ACTIVITIES = list(ACTIVITIES) * 20


def _windows(subject: str, activities: list[str | None], purity: float = 1.0) -> pl.DataFrame:
    """Feature windows with two features that are derived from the activity, so a model can learn them perfectly."""
    codes = [ACTIVITIES.index(activity) if activity else 0 for activity in activities]
    return pl.DataFrame(
        {
            "subject": subject,
            "start": [datetime(2019, 1, 12) + timedelta(seconds=i) for i in range(len(activities))],
            "activity": pl.Series(activities, dtype=pl.Enum(ACTIVITIES)),
            "purity": purity,
            "gravity_mean_thigh_x": [float(code) for code in codes],
            "movement_energy_thigh_magnitude": [float(code) ** 2 for code in codes],
        }
    )


def _write_windows(features_dir: Path, subject: str, activities: list[str | None]):
    features_dir.mkdir(parents=True, exist_ok=True)
    _windows(subject, activities).write_parquet(features_dir / f"{subject}.parquet")


def _predictions(true: list[str], predicted: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "activity": pl.Series(true, dtype=pl.Enum(ACTIVITIES)),
            "predicted": pl.Series(predicted, dtype=pl.Enum(ACTIVITIES)),
        }
    )


def test_load_windows_reads_the_labelled_windows_of_the_given_subjects(tmp_path):
    _write_windows(tmp_path, "S001", ["walking", None])
    _write_windows(tmp_path, "S002", ["running"])
    _write_windows(tmp_path, "S003", ["sitting"])

    windows = load_windows(tmp_path, ["S001", "S002"])

    assert windows["subject"].to_list() == ["S001", "S002"]
    assert windows["activity"].to_list() == ["walking", "running"]


def test_train_model_learns_the_activities():
    model = train_model(_windows("S001", ALL_ACTIVITIES), min_purity=0.0, n_estimators=10, n_jobs=1)

    predictions = predict(model, _windows("S002", list(ACTIVITIES)))

    assert predictions.columns == ["subject", "start", "activity", "predicted"]
    assert predictions["predicted"].to_list() == list(ACTIVITIES)


def test_train_model_leaves_out_windows_below_the_purity_threshold():
    # All lying windows are impure: a threshold of 0.5 keeps them, a threshold of 0.8 leaves no lying windows.
    pure = _windows("S001", [activity for activity in ALL_ACTIVITIES if activity != "lying"])
    impure_lying = _windows("S001", ["lying"] * 20, purity=0.5)
    windows = pl.concat([pure, impure_lying])

    train_model(windows, min_purity=0.5, n_estimators=10, n_jobs=1)
    with pytest.raises(ValueError, match="lying"):
        train_model(windows, min_purity=0.8, n_estimators=10, n_jobs=1)


def test_train_model_raises_without_windows_of_an_activity():
    windows = _windows("S001", [activity for activity in ALL_ACTIVITIES if activity != "cycling"])

    with pytest.raises(ValueError, match="cycling"):
        train_model(windows, min_purity=0.0, n_estimators=10, n_jobs=1)


def test_evaluate_computes_the_f1_score_of_every_activity_and_their_average():
    predictions = _predictions(
        ["walking", "walking", "sitting", "sitting"], ["walking", "sitting", "sitting", "sitting"]
    )

    metrics = evaluate(predictions)

    # walking: precision 1/1, recall 1/2, F1 2/3. sitting: precision 2/3, recall 2/2, F1 4/5.
    assert metrics["f1_walking"] == pytest.approx(2 / 3)
    assert metrics["f1_sitting"] == pytest.approx(4 / 5)
    assert metrics["f1_running"] == 0.0
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 4 / 5) / 2)
    assert metrics["accuracy"] == pytest.approx(3 / 4)


def test_evaluate_averages_only_over_the_activities_that_occur():
    # No cycling in the true activities (as in HAR70+), but one window is wrongly predicted as cycling.
    predictions = _predictions(["walking", "walking", "sitting"], ["walking", "cycling", "sitting"])

    metrics = evaluate(predictions)

    # walking: precision 1/1, recall 1/2, F1 2/3. sitting: F1 1. Cycling (F1 0) does not count in the average.
    assert metrics["f1_cycling"] == 0.0
    assert metrics["macro_f1"] == pytest.approx((2 / 3 + 1) / 2)


def test_get_confusion_matrix_counts_true_against_predicted_activities():
    predictions = _predictions(["walking", "walking", "sitting"], ["walking", "sitting", "sitting"])

    matrix = get_confusion_matrix(predictions)

    assert matrix.columns == ["activity", *ACTIVITIES]
    # One walking window was predicted as walking and one as sitting; all other counts are 0.
    assert matrix.row(0, named=True) == {
        "activity": "walking",
        **dict.fromkeys(ACTIVITIES, 0),
        "walking": 1,
        "sitting": 1,
    }
    assert matrix.filter(pl.col("activity") == "sitting")["sitting"].item() == 1


def test_predict_held_out_subject_predicts_the_held_out_subject(tmp_path):
    _write_windows(tmp_path, "S001", ALL_ACTIVITIES)
    _write_windows(tmp_path, "S002", list(ACTIVITIES))

    predictions = _predict_held_out_subject(
        tmp_path, ["S001", "S002"], "S002", min_purity=0.0, n_estimators=10, n_jobs=1
    )

    assert predictions["subject"].unique().to_list() == ["S002"]
    assert predictions["predicted"].to_list() == list(ACTIVITIES)


def test_predict_held_out_subject_does_not_train_on_the_held_out_subject(tmp_path):
    # Only the held-out subject cycles, so the model trained on the other subjects has no cycling windows.
    _write_windows(tmp_path, "S001", [activity for activity in ALL_ACTIVITIES if activity != "cycling"])
    _write_windows(tmp_path, "S002", ALL_ACTIVITIES)

    with pytest.raises(ValueError, match="cycling"):
        _predict_held_out_subject(tmp_path, ["S001", "S002"], "S002", min_purity=0.0, n_estimators=5, n_jobs=1)


def test_cross_validate_predicts_every_window_of_every_subject(tmp_path):
    for subject in ["S001", "S002", "S003"]:
        _write_windows(tmp_path, subject, ALL_ACTIVITIES)

    predictions = cross_validate(tmp_path, ["S001", "S002", "S003"], min_purity=0.0, n_estimators=10, num_workers=2)

    assert predictions["subject"].value_counts(sort=True)["count"].to_list() == [len(ALL_ACTIVITIES)] * 3
    assert predictions["predicted"].equals(predictions["activity"], check_names=False)


def test_run_window_experiment_logs_every_combination_and_returns_the_best(tracking_dir):
    def fake_cross_validate(features_dir, subjects, min_purity, n_estimators, num_workers):
        # Perfect predictions for 2 s windows with purity >= 0.8, half of them wrong otherwise.
        if features_dir == Path("features/window_2s/harth") and min_purity == 0.8:
            return _predictions(["walking", "sitting"], ["walking", "sitting"])
        return _predictions(["walking", "sitting"], ["walking", "walking"])

    with mock.patch.object(training, "cross_validate", side_effect=fake_cross_validate):
        best = run_window_experiment(Path("features"), ["S001", "S002"], n_estimators=10, num_workers=2)

    assert (best["window_s"], best["min_purity"], best["macro_f1"]) == (2, 0.8, 1.0)
    runs = mlflow.search_runs(experiment_names=["window-experiment"])
    assert len(runs) == 9
    assert set(runs["params.window_s"]) == {"1", "2", "5"}


def test_train_final_model_registers_the_model_as_champion(tracking_dir):
    harth_dir = tracking_dir / "features" / "window_2s" / "harth"
    for subject in ["S001", "S002", "S003"]:
        _write_windows(harth_dir, subject, ALL_ACTIVITIES)
    older_adult_activities = [activity for activity in ALL_ACTIVITIES if activity not in ("running", "cycling")]
    _write_windows(tracking_dir / "features" / "window_2s" / "har70plus", "501", older_adult_activities)
    split = {"harth": DatasetSplit(seed=["S001", "S002"], test=["S003"])}

    version = train_final_model(tracking_dir / "features", split, window_s=2, min_purity=0.0, n_estimators=10)

    assert version == 1
    champion = MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
    assert int(champion.version) == 1
    run = MlflowClient().get_run(champion.run_id)
    assert run.data.params["window_s"] == "2"
    assert run.data.metrics["test_macro_f1"] == 1.0
    assert run.data.metrics["har70plus_macro_f1"] == 1.0
    model = mlflow.xgboost.load_model(f"models:/{MODEL_NAME}@{CHAMPION_ALIAS}")
    assert predict(model, _windows("S004", ["cycling"]))["predicted"].to_list() == ["cycling"]


def test_main_runs_the_experiment_and_trains_the_best_combination(tmp_path, monkeypatch):
    split_file = tmp_path / "split.yaml"
    split_file.write_text("harth:\n  seed: [S012, S013]\n  test: [S015]\n")
    settings = Settings(
        features_data_dir=Path("features"),
        split_file=split_file,
        n_estimators=7,
        num_workers=3,
        mlflow_tracking_uri=f"sqlite:///{tmp_path.as_posix()}/mlflow.db",
    )
    monkeypatch.setattr(training, "get_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["training"])
    best = {"window_s": 2, "min_purity": 0.8, "macro_f1": 0.9}

    with (
        mock.patch.object(training, "run_window_experiment", return_value=best) as experiment_mock,
        mock.patch.object(training, "train_final_model", return_value=1) as final_mock,
    ):
        training.main()

    assert mlflow.get_tracking_uri() == settings.mlflow_tracking_uri
    experiment_mock.assert_called_once_with(Path("features"), ["S012", "S013"], 7, 3)
    split = final_mock.call_args.args[1]
    assert split["harth"].test == ["S015"]
    assert final_mock.call_args.args[2:] == (2, 0.8, 7)


def test_main_with_a_purity_threshold_skips_the_experiment(tmp_path, monkeypatch):
    split_file = tmp_path / "split.yaml"
    split_file.write_text("harth:\n  seed: [S012]\n  test: [S015]\n")
    settings = Settings(split_file=split_file, window_s=5, n_estimators=7, mlflow_tracking_uri="sqlite:///:memory:")
    monkeypatch.setattr(training, "get_settings", lambda: settings)
    monkeypatch.setattr("sys.argv", ["training", "--min-purity", "0.8"])

    with (
        mock.patch.object(training, "run_window_experiment") as experiment_mock,
        mock.patch.object(training, "train_final_model", return_value=1) as final_mock,
    ):
        training.main()

    experiment_mock.assert_not_called()
    assert final_mock.call_args.args[2:] == (5, 0.8, 7)
