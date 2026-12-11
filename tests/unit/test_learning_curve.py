from unittest import mock

import mlflow
import numpy as np
import polars as pl
from mlflow import MlflowClient

from src import learning_curve
from src.config import Settings
from src.constants import ACTIVITIES
from src.learning_curve import annotate, choose, run_learning_curve
from src.split import DatasetSplit
from src.training import train_model


class ThreeConfidences:
    """A model that is 0.9, 0.5 and 0.7 sure of the three windows it gets."""

    def predict_proba(self, features):
        probabilities = np.zeros((3, len(ACTIVITIES)))
        probabilities[:, 0] = [0.9, 0.5, 0.7]
        probabilities[:, 1] = 1 - probabilities[:, 0]
        return probabilities


def test_choose_takes_the_least_confident_windows_or_random_ones(feature_windows):
    pool = feature_windows("501", ["walking", "sitting", "lying"])

    uncertain = choose(ThreeConfidences(), pool, "uncertainty", 2, np.random.default_rng(0))
    random = choose(ThreeConfidences(), pool, "random", 2, np.random.default_rng(0))

    assert uncertain.tolist() == [1, 2]
    assert len(set(random.tolist())) == 2
    assert set(random.tolist()) <= {0, 1, 2}


def test_annotate_skips_impure_windows_and_makes_the_given_share_of_mistakes(feature_windows):
    windows = pl.concat(
        [
            feature_windows("501", ["walking", "sitting"], purity=0.9),
            feature_windows("501", ["lying"], purity=0.5),  # can't tell
        ]
    )

    correct = annotate(windows, noise=0.0, rng=np.random.default_rng(0))
    wrong = annotate(windows, noise=1.0, rng=np.random.default_rng(0))

    assert correct["activity"].to_list() == ["walking", "sitting"]
    assert correct["purity"].to_list() == [1.0, 1.0]
    assert wrong.height == 2
    assert all(given != true for given, true in zip(wrong["activity"], ["walking", "sitting"], strict=True))


def test_run_learning_curve_adds_every_batch_to_the_training_windows_until_the_pool_is_empty(
    tracking_dir, feature_windows
):
    seed = feature_windows("S012", list(ACTIVITIES) * 20)
    pool = feature_windows("501", list(ACTIVITIES) * 2)
    test_sets = {"har70plus": feature_windows("505", list(ACTIVITIES))}

    with (
        mock.patch.object(learning_curve, "train_model", wraps=train_model) as train,
        mlflow.start_run() as run,
    ):
        results = run_learning_curve(seed, pool, test_sets, "random", 5, 10, min_purity=0.0, n_estimators=10)

    # 14 pool windows: two full batches, then the 4 that are left, then the pool is empty.
    assert [result["annotations"] for result in results] == [0, 5, 10, 14]
    assert [call.args[0].height for call in train.call_args_list] == [140, 145, 150, 154]
    assert results[-1]["har70plus_macro_f1"] == 1.0
    history = MlflowClient().get_metric_history(run.info.run_id, "har70plus_macro_f1")
    assert [metric.step for metric in history] == [0, 5, 10, 14]


def test_run_learning_curve_stops_after_the_given_rounds(tracking_dir, feature_windows):
    seed = feature_windows("S012", list(ACTIVITIES) * 20)
    pool = feature_windows("501", list(ACTIVITIES) * 2)
    test_sets = {"har70plus": feature_windows("505", list(ACTIVITIES))}

    with mlflow.start_run():
        results = run_learning_curve(seed, pool, test_sets, "uncertainty", 3, 2, min_purity=0.0, n_estimators=10)

    assert [result["annotations"] for result in results] == [0, 3, 6]


def test_main_runs_every_strategy_and_draws_the_curves(tracking_dir, monkeypatch, feature_windows):
    settings = Settings(n_estimators=10, mlflow_tracking_uri=mlflow.get_tracking_uri())
    split = {"harth": DatasetSplit(seed=["S012"], test=["S015"]), "har70plus": DatasetSplit(pool=["502"], test=["501"])}
    monkeypatch.setattr(learning_curve, "get_settings", lambda: settings)
    monkeypatch.setattr(learning_curve, "load_split", lambda path: split)
    monkeypatch.setattr(
        learning_curve, "load_windows", lambda path, subjects: feature_windows(subjects[0], ["walking"])
    )
    monkeypatch.setattr("sys.argv", ["learning_curve", "--rounds", "1", "--noise", "0.1"])
    curve = [{"annotations": n, "harth_macro_f1": 0.9, "har70plus_macro_f1": 0.7, "score": 0.8} for n in (0, 100)]

    with mock.patch.object(learning_curve, "run_learning_curve", return_value=curve) as run:
        learning_curve.main()

    assert [call.args[3] for call in run.call_args_list] == ["uncertainty", "random"]
    assert run.call_args.args[4:] == (100, 1, 0.8, 10, 0.1, 0)
    assert sorted(run.call_args.args[2]) == ["har70plus", "harth"]
    assert (tracking_dir / "reports/learning_curve_noise_0.1.png").stat().st_size > 0
    runs = mlflow.search_runs(experiment_names=["learning-curve"])
    assert sorted(runs["params.strategy"]) == ["random", "uncertainty"]
