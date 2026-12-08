"""What MySQL does differently from the SQLite of the unit tests."""

from datetime import datetime

import pytest
from sqlalchemy import insert
from sqlalchemy.exc import DataError, IntegrityError

from src.database import annotations, get_window_ids, windows

WINDOW = {
    "dataset": "harth",
    "subject": "S012",
    "block": 0,
    "start": datetime(2019, 1, 12, 0, 0, 2, 500000),
    "end": datetime(2019, 1, 12, 0, 0, 7, 480000),
    "split": "pool",
}


def test_mysql_keeps_the_microseconds_of_a_window_start(mysql):
    with mysql.begin() as connection:
        connection.execute(insert(windows), [WINDOW])

        assert get_window_ids(connection, "harth")["start"].to_list() == [WINDOW["start"]]


def test_mysql_rejects_an_annotation_of_a_window_that_does_not_exist(mysql):
    with pytest.raises(IntegrityError), mysql.begin() as connection:
        connection.execute(insert(annotations), [{"window_id": 1, "annotator": "a", "decision": "cant_tell"}])


def test_mysql_rejects_an_activity_that_does_not_exist(mysql):
    with mysql.begin() as connection:
        connection.execute(insert(windows), [WINDOW])
    annotation = {"window_id": 1, "annotator": "a", "decision": "relabel", "activity": "dancing"}

    with pytest.raises(DataError), mysql.begin() as connection:
        connection.execute(insert(annotations), [annotation])
