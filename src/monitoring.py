"""
Monitoring of the batch jobs. A job ends before Prometheus could scrape it, so it pushes its metrics to the Pushgateway,
which keeps them for Prometheus until the next run replaces them.
"""

import polars as pl
from prometheus_client import CollectorRegistry, pushadd_to_gateway
from scipy.stats import entropy

from src.constants import ACTIVITIES


def push_metrics(url: str | None, job: str, registry: CollectorRegistry):
    if url:
        pushadd_to_gateway(url, job=job, registry=registry)


def population_stability_index(expected: pl.Series, actual: pl.Series) -> float:
    e, a = (_counts(series) for series in (expected, actual))
    return float(entropy(a, e) + entropy(e, a))


def _counts(predicted: pl.Series) -> list[int]:
    return [(predicted == activity).sum() + 1 for activity in ACTIVITIES]
