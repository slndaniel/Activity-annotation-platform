from datetime import datetime, timedelta

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api
from src.config import Settings
from src.constants import ACTIVITIES
from src.prelabel import Champion

START = datetime(2019, 1, 12)


class FakeModel:
    """Predicts sitting (0.9) or walking (0.1) for every window, and checks that it gets the 161 features."""

    def predict_proba(self, features):
        assert features.shape[1] == 161
        probabilities = np.zeros(len(ACTIVITIES))
        probabilities[[ACTIVITIES.index("sitting"), ACTIVITIES.index("walking")]] = [0.9, 0.1]
        return np.tile(probabilities, (len(features), 1))


def _fragment(seconds: float, rate_hz: int = 50) -> dict:
    """A request body with a slow sine on every axis, sampled at rate_hz."""
    samples = []
    for i in range(round(seconds * rate_hz)):
        value = float(np.sin(i / rate_hz))
        axes = dict.fromkeys(["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"], value)
        samples.append({"timestamp": (START + timedelta(seconds=i / rate_hz)).isoformat(), **axes})
    return {"samples": samples}


def _client(monkeypatch, tmp_path, champion=None, database_url=None) -> TestClient:
    settings = Settings(window_s=5, database_url=database_url or f"sqlite:///{tmp_path.as_posix()}/annotations.db")
    monkeypatch.setattr(api, "get_settings", lambda: settings)

    def load_champion(window_s):
        if champion is None:
            raise ValueError("No champion.")
        return champion

    monkeypatch.setattr(api, "load_champion", load_champion)
    return TestClient(api.app)


@pytest.fixture
def client(monkeypatch, tmp_path):
    """The API with the fake model as champion version 3 and an empty SQLite database."""
    with _client(monkeypatch, tmp_path, Champion(FakeModel(), 3)) as client:
        yield client


def test_health_answers_without_a_model(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        assert client.get("/health").json() == {"status": "ok"}


def test_ready_with_the_model_and_the_database(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": 3}


def test_ready_and_predict_without_a_model_give_503(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=_fragment(10)).status_code == 503


def test_ready_without_the_database_gives_503(monkeypatch, tmp_path):
    database_url = f"sqlite:///{tmp_path.as_posix()}/missing/annotations.db"
    with _client(monkeypatch, tmp_path, Champion(FakeModel(), 3), database_url) as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "The database is not reachable."}


def test_predict_gives_every_window_away_from_the_edges(client):
    # 12 s: 2 s margins leave 8 s, which fit 5 s windows starting at 2 and 4.5 s.
    response = client.post("/predict", json=_fragment(12))

    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == 3
    assert [window["start"] for window in body["windows"]] == ["2019-01-12T00:00:02", "2019-01-12T00:00:04.500000"]
    first = body["windows"][0]
    assert (first["predicted"], first["confidence"]) == ("sitting", 0.9)
    assert first["probabilities"]["walking"] == 0.1


def test_predict_downsamples_a_100_hz_fragment(client):
    response = client.post("/predict", json=_fragment(12, rate_hz=100))

    assert len(response.json()["windows"]) == 2


def test_predict_rejects_a_fragment_that_is_too_short(client):
    response = client.post("/predict", json=_fragment(8))

    assert response.status_code == 422
    assert response.json() == {"detail": "The fragment needs at least 9 s of samples without gaps."}


def test_predict_rejects_a_sample_rate_that_is_not_a_multiple_of_50_hz(client):
    response = client.post("/predict", json=_fragment(12, rate_hz=30))

    assert response.status_code == 422
    assert "30 Hz" in response.json()["detail"]


def test_predict_rejects_a_timestamp_with_a_time_zone(client):
    body = _fragment(12)
    body["samples"][0]["timestamp"] += "+01:00"

    assert client.post("/predict", json=body).status_code == 422
