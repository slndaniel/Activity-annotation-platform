"""
The annotation store: the tables in MySQL and the queries

The windows table only holds what the platform knows without labels. The true activities of the pool windows are in
the oracle table, which only the simulated annotator and the evaluation may read.
"""

import polars as pl
from sqlalchemy import (
    JSON,
    Column,
    Connection,
    DateTime,
    Engine,
    Enum,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    UniqueConstraint,
    func,
    select,
)
from sqlalchemy.dialects import mysql

from src.constants import ACTIVITIES, ACTIVITY_COLUMN, END_COLUMN, START_COLUMN, SUBJECT_COLUMN

# MySQL keeps only whole seconds in a DATETIME by default, but windows start every 2.5 s: fsp=6 keeps microseconds.
PRECISE_DATETIME = DateTime().with_variant(mysql.DATETIME(fsp=6), "mysql")
ACTIVITY = Enum(*ACTIVITIES, name="activity")
SPLIT_SETS = ("seed", "pool", "test")
DECISIONS = ("accept", "relabel", "cant_tell")

metadata = MetaData()

windows = Table(
    "windows",
    metadata,
    Column("window_id", Integer, primary_key=True),
    Column("dataset", String(32), nullable=False),
    Column(SUBJECT_COLUMN, String(32), nullable=False),
    Column("block", Integer, nullable=False),
    Column(START_COLUMN, PRECISE_DATETIME, nullable=False),
    Column("end", PRECISE_DATETIME, nullable=False),
    Column("split", Enum(*SPLIT_SETS, name="split"), nullable=False),
    # A window is identified by where it starts, so registering a dataset twice cannot add it twice.
    UniqueConstraint("dataset", SUBJECT_COLUMN, START_COLUMN),
)

predictions = Table(
    "predictions",
    metadata,
    Column("prediction_id", Integer, primary_key=True),
    Column("window_id", ForeignKey("windows.window_id"), nullable=False),
    Column("model_version", Integer, nullable=False),
    Column("predicted", ACTIVITY, nullable=False),
    # The probability of the predicted activity, a low confidence puts the window early in the annotation queue.
    Column("confidence", Float, nullable=False),
    Column("probabilities", JSON, nullable=False),
    Column("created_at", DateTime, nullable=False, server_default=func.now()),
    UniqueConstraint("window_id", "model_version"),
)

annotations = Table(
    "annotations",
    metadata,
    Column("annotation_id", Integer, primary_key=True),
    Column("window_id", ForeignKey("windows.window_id"), nullable=False),
    Column("annotator", String(64), nullable=False),
    Column("decision", Enum(*DECISIONS, name="decision"), nullable=False),
    # The accepted or relabeled activity, empty when the annotator cannot tell.
    Column("activity", ACTIVITY),
    Column("shown_model_version", Integer),
    Column("created_at", DateTime, nullable=False, server_default=func.now()),
    UniqueConstraint("window_id", "annotator"),
)

oracle = Table(
    "oracle",
    metadata,
    Column("window_id", ForeignKey("windows.window_id"), primary_key=True),
    Column("activity", ACTIVITY, nullable=False),
    Column("purity", Float, nullable=False),
)

WINDOW_ID_SCHEMA = {"window_id": pl.Int64, SUBJECT_COLUMN: pl.String, START_COLUMN: pl.Datetime("us")}


ANNOTATED_SCHEMA = {
    SUBJECT_COLUMN: pl.String,
    START_COLUMN: pl.Datetime("us"),
    END_COLUMN: pl.Datetime("us"),
    ACTIVITY_COLUMN: pl.Enum(ACTIVITIES),
    "split": pl.String,
    "annotator": pl.String,
}


def create_tables(engine: Engine):
    """Creates the tables that do not exist yet; existing tables and their rows are kept."""
    metadata.create_all(engine)


def get_window_ids(connection: Connection, dataset: str) -> pl.DataFrame:
    """The window_id, subject and start of every registered window of the dataset."""
    query = select(windows.c.window_id, windows.c[SUBJECT_COLUMN], windows.c[START_COLUMN]).where(
        windows.c.dataset == dataset
    )
    return pl.DataFrame(connection.execute(query).all(), schema=WINDOW_ID_SCHEMA, orient="row")


def get_annotated_windows(connection: Connection, dataset: str) -> pl.DataFrame:
    """
    Every window of the dataset that an annotator accepted or relabelled, with that activity. When several annotators
    decided about a window, the latest decision counts. Windows that nobody could tell are left out.
    """
    query = (
        select(
            windows.c[SUBJECT_COLUMN],
            windows.c[START_COLUMN],
            windows.c[END_COLUMN],
            annotations.c.activity,
            windows.c.split,
            annotations.c.annotator,
        )
        .join(annotations, annotations.c.window_id == windows.c.window_id)
        .where(windows.c.dataset == dataset, annotations.c.decision != "cant_tell")
        .order_by(annotations.c.annotation_id)
    )
    annotated = pl.DataFrame(connection.execute(query).all(), schema=ANNOTATED_SCHEMA, orient="row")
    return annotated.unique([SUBJECT_COLUMN, START_COLUMN], keep="last", maintain_order=True)
