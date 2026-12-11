import time
from datetime import datetime, timedelta
from unittest import mock

import numpy as np
import polars as pl
import pytest
from prometheus_client import REGISTRY
from sqlalchemy import func, select, update

from src import api
from src.database import annotations, oracle, predictions, windows
from src.prelabel import Champion

START = datetime(2019, 1, 12)
SITTING, WALKING = 7, 1


def _fragment(seconds: float, rate_hz: int = 50) -> dict:
    """A request body for /predict with a slow sine on every axis, sampled at rate_hz."""
    samples = []
    for i in range(round(seconds * rate_hz)):
        value = float(np.sin(i / rate_hz))
        axes = dict.fromkeys(["back_x", "back_y", "back_z", "thigh_x", "thigh_y", "thigh_z"], value)
        samples.append({"timestamp": (START + timedelta(seconds=i / rate_hz)).isoformat(), **axes})
    return {"samples": samples}


@pytest.fixture
def uploaded(client, recording_csv):
    """
    S100 of HARTH uploaded: 17 s, sitting until 9.5 s and then walking. The 2 s margins leave 13 s, which fit four 5 s
    windows (1 to 4) that start at 2, 4.5, 7 and 9.5 s: sitting, sitting, half of each and walking.
    """
    csv = recording_csv(17, label_at=lambda second: SITTING if second < 9.5 else WALKING)
    return client.post("/recordings/harth", files={"file": ("S100.csv", csv)})


def _rows(engine, query) -> list[tuple]:
    with engine.connect() as connection:
        return [tuple(row) for row in connection.execute(query)]


def test_health_answers_without_a_model(api_client):
    with api_client(None) as client:
        assert client.get("/health").json() == {"status": "ok", "env": "dev"}


def test_ready_with_the_model_and_the_database(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": 3}


def test_endpoints_without_a_model_give_503(api_client):
    with api_client(None) as client:
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=_fragment(10)).status_code == 503
        assert client.get("/tasks/next", params={"dataset": "harth"}).status_code == 503


def test_the_api_loads_a_promoted_champion_by_itself(api_client, engine, fake_champion, monkeypatch):
    promoted = Champion(fake_champion.model, 4)
    with api_client(fake_champion, champion_poll_s=0.01) as client:
        assert client.get("/ready").json()["model_version"] == 3
        monkeypatch.setattr(api, "load_champion", lambda window_s, current: promoted)
        deadline = time.monotonic() + 5
        while client.get("/ready").json()["model_version"] != 4 and time.monotonic() < deadline:
            time.sleep(0.01)

        assert client.get("/ready").json()["model_version"] == 4


def test_the_api_keeps_its_champion_when_loading_fails(api_client, engine, fake_champion, monkeypatch):
    attempts = []

    def unreachable_registry(window_s, current):
        attempts.append(current)
        raise ConnectionError("MLflow is not reachable.")

    with api_client(fake_champion, champion_poll_s=0.01) as client:
        monkeypatch.setattr(api, "load_champion", unreachable_registry)
        time.sleep(0.2)

        assert client.get("/ready").json()["model_version"] == 3
    assert len(attempts) > 1


def test_ready_without_the_database_gives_503(api_client, tmp_path):
    with api_client(Champion(None, 3), f"sqlite:///{tmp_path.as_posix()}/missing/annotations.db") as client:
        response = client.get("/ready")

    assert response.status_code == 503
    assert response.json() == {"detail": "The database is not reachable."}


def test_endpoints_without_the_database_give_503(api_client, tmp_path):
    with api_client(Champion(None, 3), f"sqlite:///{tmp_path.as_posix()}/missing/annotations.db") as client:
        response = client.get("/tasks/next", params={"dataset": "harth"})

    assert (response.status_code, response.json()) == (503, {"detail": "The database is not reachable."})


def _metric(name: str, **labels) -> float:
    """The current value of a metric of the API, 0 when it has not been counted yet."""
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_metrics_count_every_request_by_route_and_status(client, monkeypatch):
    labels = {"method": "DELETE", "route": "/recordings/{dataset}/{subject}"}
    not_found = _metric("har_http_requests_total", status="404", **labels)
    crashed = _metric("har_http_requests_total", status="500", **labels)

    client.delete("/recordings/harth/S999")
    monkeypatch.setattr(api, "load_split", mock.Mock(side_effect=RuntimeError("A bug.")))
    with pytest.raises(RuntimeError):
        client.delete("/recordings/harth/S999")

    assert _metric("har_http_requests_total", status="404", **labels) == not_found + 1
    assert _metric("har_http_requests_total", status="500", **labels) == crashed + 1
    metrics = client.get("/metrics")
    assert metrics.headers["content-type"].startswith("text/plain")
    assert 'har_http_request_duration_seconds_count{route="/recordings/{dataset}/{subject}"}' in metrics.text
    assert "har_model_version 3.0" in metrics.text


def test_metrics_count_the_predicted_activities_and_the_decisions(client, uploaded):
    sitting = _metric("har_predicted_windows_total", activity="sitting")
    confident = _metric("har_prediction_confidence_bucket", le="0.9")
    accepted = _metric("har_annotations_total", dataset="harth", decision="accept")
    annotation = {"window_id": 1, "annotator": "a", "decision": "accept", "activity": "sitting"}

    client.post("/predict", json=_fragment(12))
    client.post("/annotations", json=annotation)
    client.post("/annotations", json=annotation)  # 409: not counted

    assert _metric("har_predicted_windows_total", activity="sitting") == sitting + 2
    assert _metric("har_prediction_confidence_bucket", le="0.9") == confident + 2
    assert _metric("har_annotations_total", dataset="harth", decision="accept") == accepted + 1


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
    assert response.json() == {"detail": "The fragment needs at least 9 s without gaps."}


def test_predict_rejects_a_sample_rate_that_is_not_a_multiple_of_50_hz(client):
    response = client.post("/predict", json=_fragment(12, rate_hz=30))

    assert response.status_code == 422
    assert "30 Hz" in response.json()["detail"]


def test_predict_rejects_a_timestamp_with_a_time_zone(client):
    body = _fragment(12)
    body["samples"][0]["timestamp"] += "+01:00"

    assert client.post("/predict", json=body).status_code == 422


def test_upload_adds_the_windows_to_the_pool_with_their_labels_in_the_oracle(uploaded, engine, tmp_path):
    assert uploaded.status_code == 201
    assert uploaded.json() == {"subject": "S100", "windows": 4, "predicted": 4, "model_version": 3}
    for path in ["raw/harth/S100.csv", "interim/harth/S100.parquet", "features/window_5s/harth/S100.parquet"]:
        assert (tmp_path / "data" / path).exists()
    assert _rows(engine, select(windows.c.split).distinct()) == [("pool",)]
    # A tie goes to the first activity in ACTIVITIES, walking.
    assert _rows(engine, select(oracle.c.activity, oracle.c.purity)) == [
        ("sitting", 1.0),
        ("sitting", 1.0),
        ("walking", 0.5),
        ("walking", 1.0),
    ]


def test_upload_of_a_registered_subject_gives_409(client, uploaded, recording_csv):
    response = client.post("/recordings/harth", files={"file": ("S100.csv", recording_csv(17))})

    assert response.status_code == 409


def test_upload_of_an_invalid_file_gives_422_and_keeps_nothing(client, tmp_path):
    response = client.post("/recordings/harth", files={"file": ("S100.csv", b"timestamp,back_x\n")})

    assert response.status_code == 422
    assert "missing the columns" in response.json()["detail"]
    assert not (tmp_path / "data/raw/harth/S100.csv").exists()


def test_upload_of_a_recording_without_windows_gives_422(client, recording_csv):
    response = client.post("/recordings/harth", files={"file": ("S100.csv", recording_csv(8))})

    assert response.status_code == 422
    assert "long enough for one window" in response.json()["detail"]


def test_delete_recording_removes_its_rows_and_files(client, uploaded, engine, tmp_path):
    client.post("/annotations", json={"window_id": 1, "annotator": "a", "decision": "accept", "activity": "sitting"})

    response = client.delete("/recordings/harth/S100")

    assert response.json() == {"subject": "S100", "windows": 4}
    for table in [windows, predictions, oracle, annotations]:
        assert _rows(engine, select(func.count()).select_from(table)) == [(0,)]
    assert not list((tmp_path / "data").rglob("S100.*"))


def test_delete_of_a_subject_of_the_split_gives_409(client):
    assert client.delete("/recordings/harth/S012").status_code == 409


def test_delete_of_an_unknown_recording_gives_404(client):
    assert client.delete("/recordings/harth/S999").status_code == 404


def test_next_task_gives_the_least_confident_window_with_its_signals(client, uploaded, engine):
    with engine.begin() as connection:
        connection.execute(update(predictions).where(predictions.c.window_id == 3).values(confidence=0.4))

    task = client.get("/tasks/next", params={"dataset": "harth"}).json()

    assert (task["window_id"], task["subject"], task["start"]) == (3, "S100", "2019-01-12T00:00:07")
    assert (task["predicted"], task["confidence"], task["model_version"]) == ("sitting", 0.4, 3)
    assert task["probabilities"]["walking"] == 0.1
    # 5 s at 50 Hz.
    assert [len(values) for values in task["signals"].values()] == [250] * 6


def test_next_task_skips_annotated_windows_and_predictions_of_other_versions(client, uploaded, engine):
    with engine.begin() as connection:
        connection.execute(update(predictions).where(predictions.c.window_id == 2).values(model_version=2))
    client.post("/annotations", json={"window_id": 1, "annotator": "a", "decision": "cant_tell"})

    assert client.get("/tasks/next", params={"dataset": "harth"}).json()["window_id"] == 3


def test_next_task_at_random_picks_one_of_the_open_windows(client, uploaded, monkeypatch):
    monkeypatch.setattr("src.api.random.randrange", lambda count: count - 1)

    task = client.get("/tasks/next", params={"dataset": "harth", "strategy": "random"}).json()

    assert task["window_id"] == 4


def test_next_task_without_open_windows_gives_404(client):
    response = client.get("/tasks/next", params={"dataset": "har70plus", "strategy": "random"})

    assert response.status_code == 404


def test_annotations_stores_each_decision_once_per_annotator(client, uploaded, engine):
    annotation = {"window_id": 4, "annotator": "a", "decision": "relabel", "activity": "walking"}

    first = client.post("/annotations", json=annotation | {"shown_model_version": 3})
    again = client.post("/annotations", json=annotation)

    assert (first.status_code, first.json()) == (201, {"annotation_id": 1})
    assert again.status_code == 409


@pytest.mark.parametrize(
    "decision, activity", [("accept", None), ("relabel", None), ("cant_tell", "walking"), ("guess", "walking")]
)
def test_annotations_rejects_a_decision_that_does_not_fit_its_activity(client, decision, activity):
    response = client.post(
        "/annotations", json={"window_id": 1, "annotator": "a", "decision": decision, "activity": activity}
    )

    assert response.status_code == 422


def test_the_annotation_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "<title>Activity annotation</title>" in response.text


SEED_LABELS = [("S012", "walking", "seed", "dataset", None), ("S012", "sitting", "seed", "dataset", None)]
ANNOTATION_LABELS = [("S100", "walking", "pool", "annotation", "a")]


@pytest.mark.parametrize(
    "labels, expected",
    [("dataset", SEED_LABELS), ("annotations", ANNOTATION_LABELS), ("all", SEED_LABELS + ANNOTATION_LABELS)],
)
def test_export_gives_the_chosen_labels_with_their_source(client, uploaded, write_features, tmp_path, labels, expected):
    # S012 is a seed subject in configs/split.yaml. The uploaded S100 is in the pool: only its annotations count.
    write_features(tmp_path / "data/features/window_5s/harth", "S012", ["walking", "sitting"])
    client.post("/annotations", json={"window_id": 4, "annotator": "a", "decision": "relabel", "activity": "walking"})
    client.post("/annotations", json={"window_id": 3, "annotator": "a", "decision": "cant_tell"})

    response = client.get("/export", params={"dataset": "harth", "labels": labels})

    assert response.headers["content-disposition"] == f'attachment; filename="harth_{labels}.csv"'
    exported = pl.read_csv(response.content)
    assert exported.columns == ["subject", "start", "end", "activity", "split", "source", "annotator"]
    assert exported.select("subject", "activity", "split", "source", "annotator").rows() == expected
