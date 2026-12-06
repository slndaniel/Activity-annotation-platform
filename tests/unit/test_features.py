from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest

from src import features
from src.config import Settings
from src.constants import ACTIVITIES, SENSOR_COLUMNS, SIGNAL_COLUMNS
from src.features import (
    extract_dataset_features,
    extract_features,
    extract_features_to_parquet,
    get_feature_columns,
    get_features_dir,
)
from src.windowing import WINDOW_SCHEMA, Windows

WINDOW_SIZE = 100  # 2 s at 50 Hz
TIME_S = np.arange(WINDOW_SIZE) / 50


def _windows(gravity: np.ndarray, movement: np.ndarray) -> Windows:
    """One window with the given gravity and movement components, each of shape (samples, 8 signals)."""
    signals = np.concatenate([gravity + movement, gravity], axis=1)[np.newaxis]
    return Windows(signals, pl.DataFrame({"subject": ["S000"]}))


def _signal(values) -> np.ndarray:
    """The same values on all 8 signals."""
    return np.tile(np.asarray(values, dtype=float).reshape(-1, 1), (1, len(SIGNAL_COLUMNS)))


def _recording_parquet(path: Path):
    """A preprocessed recording of one 10 s block, as written by the preprocessing step."""
    timestamps = [datetime(2019, 1, 12) + timedelta(milliseconds=20 * i) for i in range(500)]
    pl.DataFrame(
        {
            "subject": "S000",
            "block": pl.Series([0] * 500, dtype=pl.UInt32),
            "timestamp": timestamps,
            **{column: np.sin(2 * np.pi * 2 * np.arange(500) / 50) for column in SENSOR_COLUMNS},
            "activity": pl.Series(["walking"] * 500, dtype=pl.Enum(ACTIVITIES)),
        }
    ).write_parquet(path)


def test_extract_features_adds_161_features_to_the_metadata():
    windows = _windows(_signal(np.full(WINDOW_SIZE, -1.0)), _signal(np.sin(2 * np.pi * 2 * TIME_S)))

    extracted = extract_features(windows)

    assert extracted.columns[0] == "subject"
    assert len(extracted.columns) == 1 + 161
    assert extracted.height == 1


def test_extract_features_describes_the_gravity_distribution():
    # Gravity rising from 0 to 1 g: mean 0.5, median 0.5, min 0, max 1.
    windows = _windows(_signal(np.linspace(0, 1, WINDOW_SIZE)), _signal(np.zeros(WINDOW_SIZE)))

    extracted = extract_features(windows).row(0, named=True)

    assert extracted["gravity_mean_back_x"] == pytest.approx(0.5)
    assert extracted["gravity_median_back_x"] == pytest.approx(0.5)
    assert extracted["gravity_min_thigh_magnitude"] == pytest.approx(0.0)
    assert extracted["gravity_max_thigh_magnitude"] == pytest.approx(1.0)
    assert extracted["gravity_cv_back_y"] == pytest.approx(extracted["gravity_std_back_y"] / 0.5)


def test_extract_features_combines_the_gravity_of_back_and_thigh():
    gravity = _signal(np.zeros(WINDOW_SIZE))
    gravity[:, SIGNAL_COLUMNS.index("back_y")] = 1.0
    gravity[:, SIGNAL_COLUMNS.index("thigh_x")] = -0.5

    extracted = extract_features(_windows(gravity, _signal(np.zeros(WINDOW_SIZE)))).row(0, named=True)

    assert extracted["gravity_mean_back_y_thigh_x"] == pytest.approx(0.25)
    assert extracted["gravity_mean_back_y_thigh_y"] == pytest.approx(0.5)


def test_extract_features_describes_a_rhythmic_movement():
    # Walking-like: a 2 Hz oscillation with an amplitude of 1 g.
    windows = _windows(_signal(np.full(WINDOW_SIZE, -1.0)), _signal(np.sin(2 * np.pi * 2 * TIME_S)))

    extracted = extract_features(windows).row(0, named=True)

    assert extracted["frequency_dominant_back_x"] == pytest.approx(2.0)
    assert extracted["frequency_centroid_back_x"] == pytest.approx(2.0, abs=0.5)
    assert extracted["movement_energy_back_x"] == pytest.approx(WINDOW_SIZE / 2)
    assert extracted["movement_skewness_back_x"] == pytest.approx(0.0, abs=1e-6)
    assert extracted["movement_correlation_back_x_thigh_z"] == pytest.approx(1.0)


def test_extract_features_detects_opposite_movements():
    movement = _signal(np.sin(2 * np.pi * 2 * TIME_S))
    movement[:, SIGNAL_COLUMNS.index("thigh_z")] *= -1

    extracted = extract_features(_windows(_signal(np.full(WINDOW_SIZE, -1.0)), movement)).row(0, named=True)

    assert extracted["movement_correlation_back_x_thigh_z"] == pytest.approx(-1.0)


def test_extract_features_gives_zeros_instead_of_nan_without_movement():
    # Lying perfectly still on an axis without gravity: no movement and a gravity mean of 0.
    windows = _windows(_signal(np.zeros(WINDOW_SIZE)), _signal(np.zeros(WINDOW_SIZE)))

    extracted = extract_features(windows).drop("subject")

    assert extracted.row(0) == pytest.approx([0.0] * 161)


def test_extract_features_handles_no_windows():
    windows = Windows(np.empty((0, WINDOW_SIZE, 16)), pl.DataFrame(schema=WINDOW_SCHEMA))

    extracted = extract_features(windows)

    assert extracted.height == 0
    assert len(extracted.columns) == len(WINDOW_SCHEMA) + 161


def test_extract_features_to_parquet_writes_the_features_of_one_recording(tmp_path):
    _recording_parquet(tmp_path / "S000.parquet")
    output_dir = tmp_path / "features"
    output_dir.mkdir()

    output_path = extract_features_to_parquet(tmp_path / "S000.parquet", output_dir, window_s=2)

    extracted = pl.read_parquet(output_path)
    # 10 s minus two 2 s margins leaves 6 s: 2 s windows every 1 s fit 5 times.
    assert output_path == output_dir / "S000.parquet"
    assert extracted.height == 5
    assert extracted["frequency_dominant_back_x"].to_list() == pytest.approx([2.0] * 5)


def test_extract_dataset_features_processes_all_recordings(tmp_path):
    input_dir, output_dir = tmp_path / "interim", tmp_path / "features"
    input_dir.mkdir()
    for subject in ["S013", "S012"]:
        _recording_parquet(input_dir / f"{subject}.parquet")

    output_paths = extract_dataset_features(input_dir, output_dir, window_s=2, num_workers=2)

    assert output_paths == [output_dir / "S012.parquet", output_dir / "S013.parquet"]
    assert all(path.exists() for path in output_paths)


def test_main_extracts_features_for_every_window_length_and_dataset(monkeypatch):
    settings = Settings(interim_data_dir=Path("interim"), features_data_dir=Path("features"), num_workers=3)
    monkeypatch.setattr(features, "get_settings", lambda: settings)

    with mock.patch.object(features, "extract_dataset_features", return_value=[]) as extract_mock:
        features.main()

    assert extract_mock.call_args_list == [
        mock.call(Path(f"interim/{dataset}"), Path(f"features/window_{window_s}s/{dataset}"), window_s, 3)
        for window_s in [1, 2, 5]
        for dataset in ["harth", "har70plus"]
    ]


def test_get_feature_columns_leaves_out_the_metadata():
    columns = ["subject", "gravity_mean_back_x", "activity", "movement_energy_back_x", "frequency_power_back_x"]

    assert get_feature_columns(columns) == ["gravity_mean_back_x", "movement_energy_back_x", "frequency_power_back_x"]


def test_get_features_dir_separates_window_lengths_and_datasets():
    assert get_features_dir(Path("data/features"), 5, "harth") == Path("data/features/window_5s/harth")
    assert get_features_dir(Path("data/features"), 5.0, "harth") == Path("data/features/window_5s/harth")
    assert get_features_dir(Path("data/features"), 2.5, "harth") == Path("data/features/window_2.5s/harth")
