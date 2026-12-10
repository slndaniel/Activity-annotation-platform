"""
Monitoring of the batch jobs. A job ends before Prometheus could scrape it, so it pushes its metrics to the Pushgateway,
which keeps them for Prometheus until the next run replaces them.
"""

import polars as pl
from prometheus_client import CollectorRegistry, pushadd_to_gateway
from scipy.stats import entropy

from src.constants import ACTIVITIES


def push_metrics(url: str | None, job: str, registry: CollectorRegistry):
    """
    Pushes the metrics of the registry to the Pushgateway at url, when there is one (not when a job runs outside
    Compose). Metrics of the job that this push does not include keep their last value.
    """
    if url:
        pushadd_to_gateway(url, job=job, registry=registry)


def population_stability_index(expected: pl.Series, actual: pl.Series) -> float:
    """
    How far the shares of the activities in actual moved away from those in expected: the Kullback-Leibler divergence
    in both directions. Below 0.1 is commonly read as no shift, above 0.25 as a large one. One extra count per activity
    keeps an activity that does not occur from making the divergence infinite.
    """
    e, a = (_counts(series) for series in (expected, actual))
    return float(entropy(a, e) + entropy(e, a))


def _counts(predicted: pl.Series) -> list[int]:
    return [(predicted == activity).sum() + 1 for activity in ACTIVITIES]
