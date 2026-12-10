from unittest import mock

import polars as pl
import pytest
from prometheus_client import CollectorRegistry

from src import monitoring
from src.monitoring import population_stability_index, push_metrics


def test_population_stability_index_is_0_for_the_same_shares():
    seed, pool = pl.Series(["walking", "sitting"] * 3), pl.Series(["sitting"] * 3 + ["walking"] * 3)

    assert population_stability_index(seed, pool) == pytest.approx(0)


def test_population_stability_index_grows_with_the_shift():
    seed = pl.Series(["walking"] * 50 + ["sitting"] * 50)
    small = pl.Series(["walking"] * 60 + ["sitting"] * 40)
    large = pl.Series(["walking"] * 95 + ["sitting"] * 5)

    assert 0 < population_stability_index(seed, small) < 0.1
    assert population_stability_index(seed, large) > 0.25


def test_push_metrics_pushes_only_when_there_is_a_pushgateway():
    registry = CollectorRegistry()

    with mock.patch.object(monitoring, "pushadd_to_gateway") as push:
        push_metrics(None, "prelabel", registry)
        push_metrics("pushgateway:9091", "prelabel", registry)

    push.assert_called_once_with("pushgateway:9091", job="prelabel", registry=registry)
