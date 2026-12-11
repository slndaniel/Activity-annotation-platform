"""Fixtures that several test files share. pytest finds this file by its name; the tests do not import it."""

from datetime import datetime, timedelta
from pathlib import Path

import mlflow
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from src import api
from src.config import Settings
from src.constants import ACTIVITIES, SENSOR_COLUMNS, TIMESTAMP_FORMAT
from src.database import create_tables
from src.prelabel import Champion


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
    mlflow.set_experiment("Default")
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


class FakeModel:
    """Predicts sitting (0.9) or walking (0.1) for every window, and checks that it gets the 161 features."""

    def predict_proba(self, features):
        assert features.shape[1] == 161
        probabilities = np.zeros(len(ACTIVITIES))
        probabilities[[ACTIVITIES.index("sitting"), ACTIVITIES.index("walking")]] = [0.9, 0.1]
        return np.tile(probabilities, (len(features), 1))


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    """
    A function that returns a test client of the API with the given champion (None: loading fails), the data
    directories in tmp_path/data and the SQLite file of the engine fixture (or database_url). Keyword arguments
    override other settings.
    """

    def make(champion: Champion | None, database_url: str | None = None, **overrides) -> TestClient:
        settings = Settings(
            window_s=5,
            raw_data_dir=tmp_path / "data/raw",
            interim_data_dir=tmp_path / "data/interim",
            features_data_dir=tmp_path / "data/features",
            database_url=database_url or f"sqlite:///{tmp_path.as_posix()}/annotations.db",
            **overrides,
        )
        monkeypatch.setattr(api, "get_settings", lambda: settings)

        def load_champion(window_s, current=None):
            if champion is None:
                raise ValueError("No champion.")
            return champion

        monkeypatch.setattr(api, "load_champion", load_champion)
        return TestClient(api.app)

    return make


@pytest.fixture
def fake_champion() -> Champion:
    """FakeModel as champion version 3."""
    return Champion(FakeModel(), 3)


@pytest.fixture
def client(api_client, engine, fake_champion):
    """The API with FakeModel as champion version 3 and an empty annotation store."""
    with api_client(fake_champion) as client:
        yield client


@pytest.fixture
def recording_csv():
    """
    A function that returns a recording file as in the datasets: seconds of samples at 50 Hz with a slow sine on every
    axis and, when label_at is given, the label code label_at(second) of each sample.
    """

    def make(seconds: float, label_at=None) -> bytes:
        lines = ["timestamp," + ",".join(SENSOR_COLUMNS) + (",label" if label_at else "")]
        for i in range(round(seconds * 50)):
            second = i / 50
            timestamp = (datetime(2019, 1, 12) + timedelta(seconds=second)).strftime(
                TIMESTAMP_FORMAT.replace("%.f", ".%f")
            )
            line = timestamp + f",{np.sin(second):.4f}" * len(SENSOR_COLUMNS)
            lines.append(line + (f",{label_at(second)}" if label_at else ""))
        return "\n".join(lines).encode()

    return make
