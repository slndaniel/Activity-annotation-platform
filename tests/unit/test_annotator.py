import sys
from collections import Counter
from unittest import mock

import pytest
from sqlalchemy import select

from src import annotator
from src.annotator import annotate
from src.config import Settings
from src.database import annotations

SITTING, WALKING = 7, 1


@pytest.fixture
def uploaded(client, recording_csv):
    """Four windows of S100: sitting, sitting, half sitting and half walking, walking. The model predicts sitting."""
    csv = recording_csv(17, label_at=lambda second: SITTING if second < 9.5 else WALKING)
    client.post("/recordings/harth", files={"file": ("S100.csv", csv)})


def test_annotate_decides_with_the_oracle_through_the_api(client, uploaded, engine):
    decisions = annotate(client, engine, "harth", "uncertainty", count=10, annotator="simulated")

    assert decisions == Counter(accept=2, cant_tell=1, relabel=1)
    with engine.connect() as connection:
        stored = connection.execute(select(annotations.c.decision, annotations.c.activity)).all()
    assert [tuple(row) for row in stored] == [
        ("accept", "sitting"),
        ("accept", "sitting"),
        ("cant_tell", None),
        ("relabel", "walking"),
    ]


def test_annotate_stops_after_count_windows(client, uploaded, engine):
    assert annotate(client, engine, "harth", "random", count=1, annotator="simulated").total() == 1


def test_main_annotates_with_the_arguments(monkeypatch, tmp_path):
    settings = Settings(database_url=f"sqlite:///{tmp_path.as_posix()}/annotations.db")
    monkeypatch.setattr(annotator, "get_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["annotator", "--dataset", "harth", "--strategy", "random", "--count", "5"])

    with mock.patch.object(annotator, "annotate", return_value=Counter(accept=5)) as annotate_mock:
        annotator.main()

    assert annotate_mock.call_args.args[2:] == ("harth", "random", 5, "simulated")
