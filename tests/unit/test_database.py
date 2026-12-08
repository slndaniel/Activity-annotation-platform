from datetime import datetime

import pytest
from sqlalchemy import insert, inspect
from sqlalchemy.exc import IntegrityError

from src.database import annotations, create_tables, get_annotated_windows, get_window_ids, windows

WINDOW = {
    "dataset": "harth",
    "subject": "S012",
    "block": 0,
    "start": datetime(2019, 1, 12, 0, 0, 2, 500000),
    "end": datetime(2019, 1, 12, 0, 0, 7, 500000),
    "split": "seed",
}


def test_create_tables_creates_the_four_tables(engine):
    assert set(inspect(engine).get_table_names()) == {"windows", "predictions", "annotations", "oracle"}


def test_create_tables_keeps_existing_rows(engine):
    with engine.begin() as connection:
        connection.execute(insert(windows), [WINDOW])

    create_tables(engine)

    with engine.connect() as connection:
        assert get_window_ids(connection, "harth").height == 1


def test_get_window_ids_returns_the_windows_of_one_dataset_with_their_exact_start(engine):
    with engine.begin() as connection:
        connection.execute(insert(windows), [WINDOW, WINDOW | {"dataset": "har70plus", "subject": "501"}])

        window_ids = get_window_ids(connection, "harth")

    assert window_ids.columns == ["window_id", "subject", "start"]
    assert window_ids.row(0, named=True) == {"window_id": 1, "subject": "S012", "start": WINDOW["start"]}


def test_get_window_ids_of_an_unknown_dataset_is_empty_with_the_same_columns(engine):
    with engine.connect() as connection:
        window_ids = get_window_ids(connection, "unknown")

    assert window_ids.is_empty()
    assert window_ids.columns == ["window_id", "subject", "start"]


def test_windows_rejects_the_same_window_twice(engine):
    with pytest.raises(IntegrityError), engine.begin() as connection:
        connection.execute(insert(windows), [WINDOW, WINDOW])


def test_get_annotated_windows_gives_the_latest_accepted_or_relabelled_activity(engine):
    second = WINDOW | {"start": datetime(2019, 1, 12, 0, 0, 5), "end": datetime(2019, 1, 12, 0, 0, 10)}
    with engine.begin() as connection:
        connection.execute(insert(windows), [WINDOW, second, WINDOW | {"dataset": "har70plus", "subject": "501"}])
        connection.execute(
            insert(annotations),
            [
                {"window_id": 1, "annotator": "a", "decision": "accept", "activity": "walking"},
                {"window_id": 1, "annotator": "b", "decision": "relabel", "activity": "running"},
                {"window_id": 2, "annotator": "a", "decision": "cant_tell", "activity": None},
                {"window_id": 3, "annotator": "a", "decision": "accept", "activity": "lying"},
            ],
        )

        annotated = get_annotated_windows(connection, "harth")

    assert annotated.rows() == [("S012", WINDOW["start"], WINDOW["end"], "running", "seed", "b")]
