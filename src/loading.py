from pathlib import Path

import polars as pl

from src.constants import LABEL_COLUMN, RAW_COLUMNS, SENSOR_COLUMNS, TIMESTAMP_COLUMN, TIMESTAMP_FORMAT


def load_recording(path: Path) -> pl.DataFrame:
    """
    Loads one subject recording with only the timestamp, the six sensor columns and the label.
    Extra columns that some files contain are dropped.
    Raise ValueError if one of the required columns is missing.
    """
    recording = pl.read_csv(path)
    missing_columns = set(RAW_COLUMNS) - set(recording.columns)
    if missing_columns:
        raise ValueError(f"{path.name} is missing the columns {sorted(missing_columns)}.")

    return recording.select(
        pl.col(TIMESTAMP_COLUMN).str.to_datetime(TIMESTAMP_FORMAT, time_unit="us"),
        *(pl.col(column).cast(pl.Float64) for column in SENSOR_COLUMNS),
        pl.col(LABEL_COLUMN).cast(pl.Int64),
    )
