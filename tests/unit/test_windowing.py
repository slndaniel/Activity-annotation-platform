from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from src.constants import ACTIVITIES, CHANNELS, SENSOR_COLUMNS
from src.windowing import WINDOW_SCHEMA, filter_signals, make_windows

START = datetime(2019, 1, 12)


def _recording(blocks: list[list[str | None]]) -> pl.DataFrame:
    """A preprocessed 50 Hz recording like [[<activity>], [<activity>, ...]]."""
    activities = [activity for block in blocks for activity in block]
    return pl.DataFrame(
        {
            "subject": "S000",
            "block": pl.Series([i for i, block in enumerate(blocks) for _ in block], dtype=pl.UInt32),
            # Every block starts 60 s after the previous one, so there is a gap between them.
            "timestamp": [
                START + timedelta(seconds=60 * i, milliseconds=20 * j)
                for i, block in enumerate(blocks)
                for j in range(len(block))
            ],
            **{column: np.full(len(activities), -1.0) for column in SENSOR_COLUMNS},
            "activity": pl.Series(activities, dtype=pl.Enum(ACTIVITIES)),
        }
    )


def test_filter_signals_removes_noise_above_20_hz():
    time_s = np.arange(500) / 50
    movement = np.sin(2 * np.pi * 2 * time_s)
    noise = 0.5 * np.sin(2 * np.pi * 24 * time_s)
    signals = np.stack([movement + noise] * 6, axis=1)

    filtered = filter_signals(signals)

    assert filtered.shape == (500, 16)
    assert filtered[100:-100, :6] == pytest.approx(np.stack([movement] * 6, axis=1)[100:-100], abs=0.01)


def test_filter_signals_separates_gravity_from_movement():
    # Gravity is the constant -1 g, the movement is a 3 Hz oscillation around it.
    time_s = np.arange(500) / 50
    signals = np.stack([-1 + 0.5 * np.sin(2 * np.pi * 3 * time_s)] * 6, axis=1)

    filtered = filter_signals(signals)

    assert filtered[100:-100, 8:14] == pytest.approx(-1.0, abs=0.01)


def test_filter_signals_adds_the_magnitude_of_each_sensor():
    # A back sensor that measures (0.6, 0.8, 0) g and a thigh sensor that measures (0, 0, -2) g.
    signals = np.tile([0.6, 0.8, 0.0, 0.0, 0.0, -2.0], (500, 1))

    filtered = filter_signals(signals)

    assert filtered[:, 6] == pytest.approx(1.0)
    assert filtered[:, 7] == pytest.approx(2.0)


def test_make_windows_leaves_out_the_block_margins():
    # 10 s: 2 s margin + 6 s usable + 2 s margin. A 2 s window every 1 s fits 5 times in 6 s.
    windows = make_windows(_recording([["walking"] * 500]), window_s=2, step_s=1)

    assert windows.signals.shape == (5, 100, len(CHANNELS))
    assert windows.metadata["start"].to_list() == [START + timedelta(seconds=s) for s in [2, 3, 4, 5, 6]]
    assert windows.metadata["end"].to_list() == [
        START + timedelta(seconds=s, milliseconds=980) for s in [3, 4, 5, 6, 7]
    ]


def test_make_windows_does_not_cross_gaps_and_skips_short_blocks():
    # The middle block has 299 samples, one too few for a 2 s window (100 samples) and two 2 s margins (2 x 100).
    recording = _recording([["walking"] * 500, ["walking"] * 299, ["sitting"] * 500])

    windows = make_windows(recording, window_s=2, step_s=1)

    assert windows.metadata["block"].to_list() == [0] * 5 + [2] * 5
    assert windows.metadata["activity"].to_list() == ["walking"] * 5 + ["sitting"] * 5


def test_make_windows_returns_no_windows_for_a_recording_that_is_too_short():
    windows = make_windows(_recording([["walking"] * 100]), window_s=2, step_s=1)

    assert windows.signals.shape == (0, 100, len(CHANNELS))
    assert windows.metadata.height == 0
    assert windows.metadata.schema == pl.Schema(WINDOW_SCHEMA)


def test_make_windows_gives_each_window_its_majority_activity_and_purity():
    # The windows cover the samples 100-199, 150-249, 200-299, 250-349 and 300-399.
    activities = ["walking"] * 190 + ["standing"] * 70 + ["sitting"] * 240

    windows = make_windows(_recording([activities]), window_s=2, step_s=1)

    assert windows.metadata["activity"].to_list() == ["walking", "standing", "standing", "sitting", "sitting"]
    assert windows.metadata["purity"].to_list() == pytest.approx([0.9, 0.6, 0.6, 0.9, 1.0])


def test_make_windows_gives_windows_with_unlabelled_samples_no_activity():
    # Sample 120 is unlabelled and lies only in the first window (samples 100-199).
    # The second block is like an unlabelled upload.
    activities = ["walking"] * 120 + [None] + ["walking"] * 379

    windows = make_windows(_recording([activities, [None] * 500]), window_s=2, step_s=1)

    assert windows.metadata["activity"].to_list() == [None] + ["walking"] * 4 + [None] * 5
    assert windows.metadata["purity"].null_count() == 6
