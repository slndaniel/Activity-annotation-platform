"""
The 161 window features of the HARTH and HAR70+ papers, computed as in the authors' code
(github.com/ntnu-ai-lab/harth-ml-experiments, experiments/traditional_machine_learning/src/featurizer.py).

All features are computed for all windows at once, along axis 1 (the samples) of arrays of shape
(windows, samples, signals).
"""

import logging
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product, repeat
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import kurtosis, skew

from src.config import get_settings
from src.constants import (
    DATASETS,
    MAGNITUDE_COLUMNS,
    SAMPLE_RATE_HZ,
    SENSOR_COLUMNS,
    SIGNAL_COLUMNS,
    WINDOW_LENGTHS_S,
    WINDOW_OVERLAP,
)
from src.storage import write_parquet_atomically
from src.windowing import Windows, make_windows

logger = logging.getLogger(__name__)

QUANTILES = {"min": 0.0, "q25": 0.25, "median": 0.5, "q75": 0.75, "max": 1.0}
BACK_AXES, THIGH_AXES = SENSOR_COLUMNS[:3], SENSOR_COLUMNS[3:]
# The movement signals that are correlated with each other, all pairs of axes, and the two magnitudes.
CORRELATION_PAIRS = (*combinations(SENSOR_COLUMNS, 2), MAGNITUDE_COLUMNS)

# Every feature name starts with one of these, the other columns are metadata
FEATURE_PREFIXES = ("gravity_", "movement_", "frequency_")


def get_feature_columns(columns: list[str]) -> list[str]:
    """The feature columns among columns, in their original order."""
    return [column for column in columns if column.startswith(FEATURE_PREFIXES)]


def get_features_dir(features_data_dir: Path, window_s: float, dataset: str) -> Path:
    """The directory with the feature files of one dataset for one window length (5 and 5.0 both give window_5s)."""
    return features_data_dir / f"window_{window_s:g}s" / dataset


def extract_features(windows: Windows) -> pl.DataFrame:
    """Returns the metadata of the windows with the 161 features of each window as extra columns."""
    signals = len(SIGNAL_COLUMNS)
    gravity = windows.signals[:, :, signals:]
    movement = windows.signals[:, :, :signals] - gravity
    features = {
        **_get_gravity_features(gravity),
        **_get_movement_features(movement),
        **_get_frequency_features(movement),
    }
    return windows.metadata.with_columns(pl.Series(name, values) for name, values in features.items())


def _per_signal(name: str, values: np.ndarray) -> dict[str, np.ndarray]:
    """Splits values of shape (windows, signals) into one feature per signal."""
    return {f"{name}_{signal}": values[:, i] for i, signal in enumerate(SIGNAL_COLUMNS)}


def _get_gravity_features(gravity: np.ndarray) -> dict[str, np.ndarray]:
    """The orientation of the sensors, 8 statistics per signal (64) and 9 back-thigh combinations."""
    mean, std = gravity.mean(axis=1), gravity.std(axis=1)
    quantiles = np.quantile(gravity, list(QUANTILES.values()), axis=1)
    features = {
        **_per_signal("gravity_mean", mean),
        **_per_signal("gravity_std", std),
        # The coefficient of variation std / mean, set to 0 where the mean is 0.
        **_per_signal("gravity_cv", np.divide(std, mean, out=np.zeros_like(std), where=mean != 0)),
    }
    for (name, _), values in zip(QUANTILES.items(), quantiles, strict=True):
        features |= _per_signal(f"gravity_{name}", values)
    # The average of one back axis and one thigh axis, which combines the orientations of both sensors.
    for back_axis, thigh_axis in product(BACK_AXES, THIGH_AXES):
        back_mean = mean[:, SIGNAL_COLUMNS.index(back_axis)]
        thigh_mean = mean[:, SIGNAL_COLUMNS.index(thigh_axis)]
        features[f"gravity_mean_{back_axis}_{thigh_axis}"] = (back_mean + thigh_mean) / 2
    return features


def _get_movement_features(movement: np.ndarray) -> dict[str, np.ndarray]:
    """The shape and size of the movement, 3 statistics per signal (24) and 16 correlations."""
    features = {
        # A constant signal has no skewness or kurtosis (nan), which is set to 0.
        **_per_signal("movement_skewness", np.nan_to_num(skew(movement, axis=1))),
        **_per_signal("movement_kurtosis", np.nan_to_num(kurtosis(movement, axis=1))),
        **_per_signal("movement_energy", (movement**2).sum(axis=1)),
    }
    for first, second in CORRELATION_PAIRS:
        x = movement[:, :, SIGNAL_COLUMNS.index(first)]
        y = movement[:, :, SIGNAL_COLUMNS.index(second)]
        covariance = (x * y).mean(axis=1) - x.mean(axis=1) * y.mean(axis=1)
        # The lower bound avoids dividing by 0 for a signal without movement.
        features[f"movement_correlation_{first}_{second}"] = covariance / np.maximum(
            x.std(axis=1) * y.std(axis=1), 1e-6
        )
    return features


def _get_frequency_features(movement: np.ndarray) -> dict[str, np.ndarray]:
    """of movement, 6 statistics of the frequency spectrum per signal (48)."""
    amplitudes = np.abs(np.fft.rfft(movement, axis=1))
    frequencies_hz = np.fft.rfftfreq(movement.shape[1], d=1 / SAMPLE_RATE_HZ)
    total_amplitude = amplitudes.sum(axis=1)
    weighted_frequency = (frequencies_hz[np.newaxis, :, np.newaxis] * amplitudes).sum(axis=1)
    return {
        **_per_signal("frequency_amplitude_mean", amplitudes.mean(axis=1)),
        **_per_signal("frequency_amplitude_std", amplitudes.std(axis=1)),
        **_per_signal("frequency_dominant", frequencies_hz[amplitudes.argmax(axis=1)]),
        **_per_signal("frequency_dominant_amplitude", amplitudes.max(axis=1)),
        **_per_signal("frequency_power", (amplitudes**2).sum(axis=1)),
        # The spectral centroid: the amplitude-weighted average frequency, 0 for a signal without movement.
        **_per_signal(
            "frequency_centroid",
            np.divide(
                weighted_frequency, total_amplitude, out=np.zeros_like(total_amplitude), where=total_amplitude != 0
            ),
        ),
    }


def compute_features(recording: pl.DataFrame, window_s: float) -> pl.DataFrame:
    """Cuts a preprocessed recording into overlapping windows and returns their metadata and features."""
    return extract_features(make_windows(recording, window_s, step_s=window_s * (1 - WINDOW_OVERLAP)))


def extract_features_to_parquet(path: Path, output_dir: Path, window_s: float) -> Path:
    """Computes the features of one preprocessed recording and writes them to output_dir/<subject>.parquet."""
    output_path = output_dir / path.name
    write_parquet_atomically(compute_features(pl.read_parquet(path), window_s), output_path)
    return output_path


def extract_dataset_features(input_dir: Path, output_dir: Path, window_s: float, num_workers: int) -> list[Path]:
    """Extracts the features of all recordings of a dataset in parallel, one recording per process."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(input_dir.glob("*.parquet"))
    with ProcessPoolExecutor(num_workers, mp_context=get_context("spawn")) as pool:
        return list(pool.map(extract_features_to_parquet, paths, repeat(output_dir), repeat(window_s)))


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    for window_s, dataset in product(WINDOW_LENGTHS_S, DATASETS):
        output_paths = extract_dataset_features(
            settings.interim_data_dir / dataset,
            get_features_dir(settings.features_data_dir, window_s, dataset),
            window_s,
            settings.num_workers,
        )
        logger.info(f"Extracted the features of {len(output_paths)} recordings of {dataset} with {window_s} s windows.")


if __name__ == "__main__":
    main()
