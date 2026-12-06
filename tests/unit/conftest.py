"""Fixtures that several test files share. pytest finds this file by its name; the tests do not import it."""

from datetime import datetime, timedelta
from pathlib import Path

import mlflow
import polars as pl
import pytest
from sqlalchemy import create_engine

from src.constants import ACTIVITIES
from src.database import create_tables


@pytest.fixture
def engine(tmp_path):
    """An empty annotation store in an SQLite file, with the same tables as in MySQL."""
    engine = create_engine(f"sqlite:///{tmp_path.as_posix()}/annotations.db")
    create_tables(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def tracking_dir(tmp_path, monkeypatch):
    """A new MLflow database in tmp_path. MLflow writes the artifacts (models, files) in the working directory."""
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path.as_posix()}/mlflow.db")
    return tmp_path


def _feature_windows(subject: str, activities: list[str | None], purity: float = 1.0) -> pl.DataFrame:
    """
    5 s windows every 2.5 s, as in a feature file, with two features that are derived from the activity so a model can
    learn them perfectly.
    """
    codes = [ACTIVITIES.index(activity) if activity else 0 for activity in activities]
    starts = [datetime(2019, 1, 12) + timedelta(seconds=2.5 * i) for i in range(len(activities))]
    return pl.DataFrame(
        {
            "subject": subject,
            "block": pl.Series([0] * len(activities), dtype=pl.UInt32),
            "start": starts,
            "end": [start + timedelta(seconds=5) for start in starts],
            "activity": pl.Series(activities, dtype=pl.Enum(ACTIVITIES)),
            "purity": purity,
            "gravity_mean_thigh_x": [float(code) for code in codes],
            "movement_energy_thigh_magnitude": [float(code) ** 2 for code in codes],
        }
    )


@pytest.fixture
def feature_windows():
    """The function _feature_windows(subject, activities, purity), which makes windows as in a feature file."""
    return _feature_windows


@pytest.fixture
def write_features():
    """A function that writes the windows of _feature_windows(subject, activities) to features_dir/<subject>.parquet."""

    def write(features_dir: Path, subject: str, activities: list[str | None]):
        features_dir.mkdir(parents=True, exist_ok=True)
        _feature_windows(subject, activities).write_parquet(features_dir / f"{subject}.parquet")

    return write
