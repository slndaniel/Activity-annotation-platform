"""
Fixtures of the integration tests. They need the MySQL of docker-compose.test.yml, which make integration starts and
removes again.
"""

import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from src.constants import ACTIVITIES, SENSOR_COLUMNS, TIMESTAMP_FORMAT
from src.database import create_tables, metadata

MYSQL_URL = os.environ.get("HAR_TEST_DATABASE_URL", "mysql+pymysql://har:har@localhost:3307/annotations")
# A label code of the datasets for every activity.
LABEL_CODES = {"walking": 1, "running": 2, "stairs": 4, "standing": 6, "sitting": 7, "lying": 8, "cycling": 13}


@pytest.fixture
def mysql():
    """An empty annotation store in the test MySQL. The tables are dropped again after the test."""
    engine = create_engine(MYSQL_URL)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except OperationalError:
        pytest.fail(f"There is no MySQL at {MYSQL_URL}: run the integration tests with make integration.")
    metadata.drop_all(engine)
    create_tables(engine)
    yield engine
    metadata.drop_all(engine)
    engine.dispose()


def _write_recording(path: Path, seed: int, seconds_per_activity: int = 30):
    """
    A mock recording as in the datasets: 50 Hz, every activity for seconds_per_activity, with labels. Every activity
    has its own sensor orientation (gravity) and its own movement frequency, plus noise, so a model can learn them.
    """
    rng = np.random.default_rng(seed)
    samples = seconds_per_activity * 50
    lines = ["timestamp," + ",".join(SENSOR_COLUMNS) + ",label"]
    for k, activity in enumerate(ACTIVITIES):
        angle = k * np.pi / len(ACTIVITIES)
        gravity = np.array([np.sin(angle), 0, np.cos(angle), np.cos(angle), np.sin(angle), 0])
        for i in range(samples):
            second = (k * samples + i) / 50
            movement = 0.05 * k * np.sin(2 * np.pi * 0.5 * (k + 1) * second)
            signal = gravity + movement + rng.normal(0, 0.01, 6)
            timestamp = (datetime(2019, 1, 12) + timedelta(seconds=second)).strftime(
                TIMESTAMP_FORMAT.replace("%.f", ".%f")
            )
            lines.append(f"{timestamp}," + ",".join(f"{value:.4f}" for value in signal) + f",{LABEL_CODES[activity]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


@pytest.fixture
def write_recording():
    """The function _write_recording(path, seed, seconds_per_activity), which writes a mock recording."""
    return _write_recording
