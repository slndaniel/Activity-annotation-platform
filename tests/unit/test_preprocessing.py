from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import numpy as np
import polars as pl
import pytest

from src import preprocessing
from src.config import Settings
from src.constants import ACTIVITIES, SENSOR_COLUMNS
from src.preprocessing import (
    downsample,
    map_labels,
    preprocess_dataset,
    preprocess_recording,
    preprocess_recording_to_parquet,
    split_into_blocks,
)

START = datetime(2019, 1, 12)
CSV_HEADER = "timestamp,back_x,back_y,back_z,thigh_x,thigh_y,thigh_z,label"


def _recording(offsets_ms: list[int], signal: np.ndarray | None = None) -> pl.DataFrame:
    """A recording with timestamps START + offsets, the same signal on all sensors and a block column."""
    signal = np.full(len(offsets_ms), -1.0) if signal is None else signal
    recording = pl.DataFrame(
        {
            "timestamp": [START + timedelta(milliseconds=offset) for offset in offsets_ms],
            **{column: signal for column in SENSOR_COLUMNS},
            "label": [6] * len(offsets_ms),
        }
    )
    return split_into_blocks(recording)


def _write_csv(path: Path, rows: int, interval_ms: int = 20, labelled: bool = True):
    lines = [CSV_HEADER if labelled else CSV_HEADER.removesuffix(",label")]
    for i in range(rows):
        timestamp = START + timedelta(milliseconds=i * interval_ms)
        row = f"{timestamp:%Y-%m-%d %H:%M:%S.%f},-0.9,0.1,0.2,-1.0,0.0,0.3"
        lines.append(f"{row},7" if labelled else row)
    path.write_text("\n".join(lines) + "\n")


def test_split_into_blocks_starts_a_new_block_after_each_gap():
    recording = _recording([0, 20, 40, 200, 220, 1000])

    assert recording["block"].to_list() == [0, 0, 0, 1, 1, 2]


def test_downsample_keeps_a_50_hz_recording_unchanged():
    recording = _recording([0, 20, 40, 60])

    assert downsample(recording).equals(recording)


def test_downsample_halves_a_100_hz_recording_per_block():
    recording = _recording([0, 10, 20, 30, 40, 500, 510, 520])

    downsampled = downsample(recording)

    assert downsampled["timestamp"].to_list() == [START + timedelta(milliseconds=ms) for ms in [0, 20, 40, 500, 520]]
    assert downsampled["block"].to_list() == [0, 0, 0, 1, 1]
    assert downsampled["back_x"].to_list() == pytest.approx([-1.0] * 5)


def test_downsample_removes_frequencies_above_the_new_nyquist_frequency():
    # A 40 Hz oscillation cannot be represented at 50 Hz (max 25 Hz). Simply keeping every second sample would turn it
    # into a 10 Hz oscillation of the same size (aliasing). The anti-aliasing filter must remove it instead.
    time_s = np.arange(400) / 100  # 100 Hz sampling rate
    recording = _recording(list(range(0, 4000, 10)), signal=np.sin(2 * np.pi * 40 * time_s))  # 40 Hz sine wave

    downsampled = downsample(recording)  # downsample to 50 Hz, should remove the 40 Hz signal

    middle = downsampled["back_x"].to_numpy()[50:150]  # the middle of the recording, no edge effects
    assert np.abs(middle).max() < 0.05  # the 40 Hz signal is gone, only a small residual remains


@pytest.mark.parametrize(
    "interval_ms",
    [40, 13],
    ids=["25 Hz, below the target rate", "75 Hz, not a multiple of the target rate"],
)
def test_downsample_raises_on_an_unsupported_sample_rate(interval_ms):
    recording = _recording([i * interval_ms for i in range(4)])

    with pytest.raises(ValueError, match="not a multiple"):
        downsample(recording)


def test_downsample_tolerates_timestamp_jitter():
    # HAR70+ has some 19 ms intervals between samples.
    recording = _recording([0, 19, 39, 59, 78])

    assert downsample(recording).equals(recording)


def test_map_labels_replaces_codes_with_activities():
    recording = pl.DataFrame({"label": [1, 3, 5, 130, 7]})

    mapped = map_labels(recording)

    assert mapped.columns == ["activity"]
    assert mapped.schema["activity"] == pl.Enum(ACTIVITIES)
    assert mapped["activity"].to_list() == ["walking", "standing", "stairs", "cycling", "sitting"]


def test_map_labels_gives_an_unlabelled_recording_an_empty_activity():
    mapped = map_labels(pl.DataFrame({"back_x": [-1.0, -0.9]}))

    assert mapped.schema["activity"] == pl.Enum(ACTIVITIES)
    assert mapped["activity"].to_list() == [None, None]


def test_map_labels_raises_on_unknown_code():
    with pytest.raises(ValueError, match="99"):
        map_labels(pl.DataFrame({"label": [1, 99]}))


def test_preprocess_recording_returns_the_preprocessed_columns(tmp_path):
    path = tmp_path / "S006.csv"
    _write_csv(path, rows=6, interval_ms=10)

    recording = preprocess_recording(path)

    assert recording.columns == ["subject", "block", "timestamp", *SENSOR_COLUMNS, "activity"]
    assert recording.height == 3
    assert recording["subject"].unique().to_list() == ["S006"]
    assert recording["activity"].unique().to_list() == ["sitting"]


def test_preprocess_recording_handles_an_unlabelled_upload(tmp_path):
    path = tmp_path / "upload.csv"
    _write_csv(path, rows=5, labelled=False)

    recording = preprocess_recording(path)

    assert recording.columns == ["subject", "block", "timestamp", *SENSOR_COLUMNS, "activity"]
    assert recording["activity"].null_count() == 5


def test_preprocess_recording_to_parquet_writes_one_file_per_subject(tmp_path):
    path = tmp_path / "S012.csv"
    _write_csv(path, rows=5)

    output_path = preprocess_recording_to_parquet(path, tmp_path)

    assert output_path == tmp_path / "S012.parquet"
    assert pl.read_parquet(output_path).equals(preprocess_recording(path))
    assert not list(tmp_path.glob("*.tmp"))


def test_preprocess_dataset_processes_all_recordings(tmp_path):
    raw_dir, output_dir = tmp_path / "raw", tmp_path / "interim"
    raw_dir.mkdir()
    for subject in ["S013", "S012"]:
        _write_csv(raw_dir / f"{subject}.csv", rows=5)

    output_paths = preprocess_dataset(raw_dir, output_dir, num_workers=2)

    assert output_paths == [output_dir / "S012.parquet", output_dir / "S013.parquet"]
    assert all(path.exists() for path in output_paths)


def test_main_preprocesses_every_dataset(monkeypatch):
    settings = Settings(raw_data_dir=Path("raw"), interim_data_dir=Path("interim"), num_workers=3)
    monkeypatch.setattr(preprocessing, "get_settings", lambda: settings)

    with mock.patch.object(preprocessing, "preprocess_dataset", return_value=[]) as preprocess_dataset_mock:
        preprocessing.main()

    assert preprocess_dataset_mock.call_args_list == [
        mock.call(Path("raw/harth"), Path("interim/harth"), 3),
        mock.call(Path("raw/har70plus"), Path("interim/har70plus"), 3),
    ]
