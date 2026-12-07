import logging
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from itertools import repeat
from multiprocessing import get_context
from pathlib import Path

import polars as pl
from scipy.signal import resample_poly

from src.config import get_settings
from src.constants import (
    ACTIVITIES,
    ACTIVITY_COLUMN,
    BLOCK_COLUMN,
    DATASETS,
    LABEL_COLUMN,
    LABEL_TO_ACTIVITY,
    MAX_SAMPLE_INTERVAL_S,
    MAX_SAMPLE_RATE_DEVIATION,
    SAMPLE_RATE_HZ,
    SENSOR_COLUMNS,
    SUBJECT_COLUMN,
    TIMESTAMP_COLUMN,
)
from src.loading import load_recording
from src.storage import write_parquet_atomically

logger = logging.getLogger(__name__)


def split_into_blocks(recording: pl.DataFrame) -> pl.DataFrame:
    """A new block starts after every gap between two samples."""
    is_gap = pl.col(TIMESTAMP_COLUMN).diff() > timedelta(seconds=MAX_SAMPLE_INTERVAL_S)
    return recording.with_columns(is_gap.fill_null(False).cum_sum().alias(BLOCK_COLUMN))


def downsample(recording: pl.DataFrame) -> pl.DataFrame:
    """
    Downsamples a recording that was recorded at a multiple of SAMPLE_RATE_HZ (HARTH S006 is 100 Hz) to SAMPLE_RATE_HZ.

    Each block is resampled on its own, since a filter must not run across a gap.
    """
    factor = _get_downsampling_factor(recording)
    if factor == 1:
        return recording
    blocks = recording.partition_by(BLOCK_COLUMN, maintain_order=True)
    return pl.concat([_downsample_block(block, factor) for block in blocks])


def _get_downsampling_factor(recording: pl.DataFrame) -> int:
    sample_interval_s = recording[TIMESTAMP_COLUMN].diff().median().total_seconds()
    ratio = 1 / (sample_interval_s * SAMPLE_RATE_HZ)
    factor = round(ratio)
    if factor < 1 or abs(ratio - factor) > MAX_SAMPLE_RATE_DEVIATION:
        raise ValueError(f"The sample rate {1 / sample_interval_s:.0f} Hz is not a multiple of {SAMPLE_RATE_HZ} Hz.")
    return factor


def _downsample_block(block: pl.DataFrame, factor: int) -> pl.DataFrame:
    # resample_poly low-pass filters, so that no aliasing occurs.
    signals = resample_poly(block.select(SENSOR_COLUMNS).to_numpy(), up=1, down=factor, axis=0, padtype="line")
    return block.gather_every(factor).with_columns(
        pl.Series(column, signals[:, i]) for i, column in enumerate(SENSOR_COLUMNS)
    )


def map_labels(recording: pl.DataFrame) -> pl.DataFrame:
    """
    Replaces the dataset label codes with the 7 activity classes. A recording without labels (a new upload) gets an
    empty activity column, to be filled in by the model and the annotators.

    Raise ValueError if the recording contains a label code without an activity.
    """
    if LABEL_COLUMN not in recording.columns:
        return recording.with_columns(pl.lit(None, dtype=pl.Enum(ACTIVITIES)).alias(ACTIVITY_COLUMN))
    unknown_labels = set(recording[LABEL_COLUMN].unique()) - LABEL_TO_ACTIVITY.keys()
    if unknown_labels:
        raise ValueError(f"Unknown label codes: {sorted(unknown_labels)}.")
    activity = pl.col(LABEL_COLUMN).replace_strict(LABEL_TO_ACTIVITY, return_dtype=pl.Enum(ACTIVITIES))
    return recording.with_columns(activity.alias(ACTIVITY_COLUMN)).drop(LABEL_COLUMN)


def preprocess(recording: pl.DataFrame, subject: str) -> pl.DataFrame:
    """Returns a loaded recording in blocks, at SAMPLE_RATE_HZ and with activity classes."""
    recording = recording.pipe(split_into_blocks).pipe(downsample).pipe(map_labels)
    return recording.select(
        pl.lit(subject).alias(SUBJECT_COLUMN), BLOCK_COLUMN, TIMESTAMP_COLUMN, *SENSOR_COLUMNS, ACTIVITY_COLUMN
    )


def preprocess_recording(path: Path) -> pl.DataFrame:
    """Loads and preprocesses one recording; the file name is the subject."""
    return preprocess(load_recording(path), path.stem)


def preprocess_recording_to_parquet(path: Path, output_dir: Path) -> Path:
    """Preprocesses one recording and writes it to output_dir/<subject>.parquet."""
    output_path = output_dir / f"{path.stem}.parquet"
    write_parquet_atomically(preprocess_recording(path), output_path)
    return output_path


def preprocess_dataset(raw_dir: Path, output_dir: Path, num_workers: int) -> list[Path]:
    """Preprocesses all recordings of a dataset in parallel, one recording per process."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(raw_dir.glob("*.csv"))
    with ProcessPoolExecutor(num_workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(preprocess_recording_to_parquet, paths, repeat(output_dir)))


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    for dataset in DATASETS:
        output_paths = preprocess_dataset(
            settings.raw_data_dir / dataset, settings.interim_data_dir / dataset, settings.num_workers
        )
        logger.info(f"Preprocessed {len(output_paths)} recordings of {dataset}.")


if __name__ == "__main__":
    main()
