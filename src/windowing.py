from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

from src.constants import (
    ACTIVITIES,
    ACTIVITY_COLUMN,
    BLOCK_COLUMN,
    CHANNELS,
    END_COLUMN,
    FILTER_MARGIN_S,
    FILTER_ORDER,
    GRAVITY_CUTOFF_HZ,
    NOISE_CUTOFF_HZ,
    PURITY_COLUMN,
    SAMPLE_RATE_HZ,
    SENSOR_COLUMNS,
    START_COLUMN,
    SUBJECT_COLUMN,
    TIMESTAMP_COLUMN,
)

NOISE_FILTER = butter(FILTER_ORDER, NOISE_CUTOFF_HZ, fs=SAMPLE_RATE_HZ, output="sos")
GRAVITY_FILTER = butter(FILTER_ORDER, GRAVITY_CUTOFF_HZ, fs=SAMPLE_RATE_HZ, output="sos")

WINDOW_SCHEMA = {
    SUBJECT_COLUMN: pl.String,
    BLOCK_COLUMN: pl.UInt32,
    START_COLUMN: pl.Datetime("us"),
    END_COLUMN: pl.Datetime("us"),
    ACTIVITY_COLUMN: pl.Enum(ACTIVITIES),
    PURITY_COLUMN: pl.Float64,
}


@dataclass(frozen=True)
class Windows:
    """
    The windows of one or more recordings.

    signals has shape (windows, samples per window, channels), with the channels in the order of CHANNELS.
    metadata has one row per window, in the same order, with the columns of WINDOW_SCHEMA.
    """

    signals: np.ndarray
    metadata: pl.DataFrame


def filter_signals(signals: np.ndarray) -> np.ndarray:
    """
    Removes the noise from the six signals (samples, 6), adds the magnitude of each sensor and then the
    gravity components of all eight, which gives the signals of CHANNELS (samples, 16). The movement component is the
    difference between a signal and its gravity component.

    Both filters run forward and backward (zero-phase), so the output doesnt lag.
    """
    filtered = sosfiltfilt(NOISE_FILTER, signals, axis=0)
    magnitudes = [np.linalg.norm(filtered[:, :3], axis=1), np.linalg.norm(filtered[:, 3:], axis=1)]
    filtered = np.column_stack([filtered, *magnitudes])
    gravity = sosfiltfilt(GRAVITY_FILTER, filtered, axis=0)
    return np.concatenate([filtered, gravity], axis=1)


def make_windows(recording: pl.DataFrame, window_s: float, step_s: float) -> Windows:
    """
    Cuts a preprocessed recording into overlapping windows of window_s seconds, one every step_s seconds.

    Each block is filtered on its own and windows never cross a gap. Windows within FILTER_MARGIN_S of a block edge are
    left out, so blocks shorter than window_s + 2 * FILTER_MARGIN_S give no windows at all.

    Each window gets the activity of the majority of its samples and the purity (the fraction of samples with that
    activity). A window with an unlabelled sample gets neither.
    """
    window_size = round(window_s * SAMPLE_RATE_HZ)
    step = round(step_s * SAMPLE_RATE_HZ)
    margin = round(FILTER_MARGIN_S * SAMPLE_RATE_HZ)

    signals = [np.empty((0, window_size, len(CHANNELS)))]
    metadata = [pl.DataFrame(schema=WINDOW_SCHEMA)]
    for block in recording.partition_by(BLOCK_COLUMN, maintain_order=True):
        if block.height < window_size + 2 * margin:
            continue
        block_signals = filter_signals(block.select(SENSOR_COLUMNS).to_numpy())[margin:-margin]
        signals.append(sliding_window_view(block_signals, window_size, axis=0)[::step].transpose(0, 2, 1))
        metadata.append(_get_window_metadata(block[margin:-margin], window_size, step))
    return Windows(np.concatenate(signals), pl.concat(metadata))


def _get_window_metadata(block: pl.DataFrame, window_size: int, step: int) -> pl.DataFrame:
    starts = np.arange(0, block.height - window_size + 1, step)
    # Count per window how many samples have each activity, shape (windows, activities).
    is_activity = np.stack([block[ACTIVITY_COLUMN].eq(activity).fill_null(False) for activity in ACTIVITIES], axis=1)
    counts = sliding_window_view(is_activity, window_size, axis=0)[::step].sum(axis=2)
    is_labelled = pl.col("is_labelled")
    # argmax picks the first activity in ACTIVITIES when two activities have the same count.
    return (
        pl.DataFrame(
            {
                SUBJECT_COLUMN: block[SUBJECT_COLUMN].gather(starts),
                BLOCK_COLUMN: block[BLOCK_COLUMN].gather(starts),
                START_COLUMN: block[TIMESTAMP_COLUMN].gather(starts),
                END_COLUMN: block[TIMESTAMP_COLUMN].gather(starts + window_size - 1),
                ACTIVITY_COLUMN: pl.Series([ACTIVITIES[i] for i in counts.argmax(axis=1)], dtype=pl.Enum(ACTIVITIES)),
                PURITY_COLUMN: counts.max(axis=1) / window_size,
                "is_labelled": counts.sum(axis=1) == window_size,
            }
        )
        .with_columns(pl.when(is_labelled).then(pl.col(column)) for column in [ACTIVITY_COLUMN, PURITY_COLUMN])
        .drop("is_labelled")
    )
