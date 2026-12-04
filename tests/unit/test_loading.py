from datetime import datetime

import polars as pl
import pytest

from src.constants import REQUIRED_COLUMNS
from src.loading import load_recording

HEADER = "timestamp,back_x,back_y,back_z,thigh_x,thigh_y,thigh_z,label"
ROW = "2019-01-12 00:00:00.020,-0.9,0.1,0.2,-1.0,0.0,0.3,6"


def _write_csv(tmp_path, *lines: str):
    path = tmp_path / "S000.csv"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_load_recording_returns_the_raw_columns_in_fixed_types(tmp_path):
    recording = load_recording(_write_csv(tmp_path, HEADER, ROW))

    assert recording.columns == [*REQUIRED_COLUMNS, "label"]
    assert recording.schema["timestamp"] == pl.Datetime("us")
    assert recording.schema["back_x"] == pl.Float64
    assert recording.schema["label"] == pl.Int64
    assert recording.row(0) == (datetime(2019, 1, 12, 0, 0, 0, 20_000), -0.9, 0.1, 0.2, -1.0, 0.0, 0.3, 6)


@pytest.mark.parametrize(
    "header, row",
    [
        # Like HARTH S015 and S021: an extra "index" column.
        (
            "timestamp,index,back_x,back_y,back_z,thigh_x,thigh_y,thigh_z,label",
            "2019-01-12 00:00:00.020,0,-0.9,0.1,0.2,-1.0,0.0,0.3,6",
        ),
        # Like HARTH S023: an extra unnamed column in front.
        (
            ",timestamp,back_x,back_y,back_z,thigh_x,thigh_y,thigh_z,label",
            "0,2019-01-12 00:00:00.020,-0.9,0.1,0.2,-1.0,0.0,0.3,6",
        ),
    ],
    ids=["index column", "unnamed column"],
)
def test_load_recording_drops_extra_columns(tmp_path, header, row):
    recording = load_recording(_write_csv(tmp_path, header, row))

    assert recording.columns == [*REQUIRED_COLUMNS, "label"]


def test_load_recording_parses_nanosecond_timestamps(tmp_path):
    # Like HARTH S020, which has nanoseconds instead of milliseconds.
    row = "2016-12-05 13:17:56.548657565,-0.9,0.1,0.2,-1.0,0.0,0.3,6"

    recording = load_recording(_write_csv(tmp_path, HEADER, row))

    assert recording["timestamp"].to_list() == [datetime(2016, 12, 5, 13, 17, 56, 548_657)]


def test_load_recording_accepts_a_recording_without_labels(tmp_path):
    path = _write_csv(tmp_path, HEADER.removesuffix(",label"), ROW.removesuffix(",6"))

    recording = load_recording(path)

    assert recording.columns == list(REQUIRED_COLUMNS)


def test_load_recording_raises_on_missing_column(tmp_path):
    path = _write_csv(tmp_path, HEADER.replace("thigh_z,", ""), ROW.replace(",0.3,", ","))

    with pytest.raises(ValueError, match="thigh_z"):
        load_recording(path)
