"""
The HTTP API: online predictions for a raw sensor fragment, the upload of new recordings, the annotation tasks and
decisions with a minimal annotation page, and the health checks that Kubernetes uses.

/predict and the upload run the same preprocessing, windowing and feature code as the batch pipeline, so a window gets
the same prediction online as in the pre-labels.
"""

import asyncio
import logging
import random
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import mlflow
import polars as pl
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, NaiveDatetime, model_validator
from sqlalchemy import create_engine, delete, exists, func, insert, select, text
from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError

from src.config import get_settings
from src.constants import (
    ACTIVITIES,
    ACTIVITY_COLUMN,
    DATASETS,
    END_COLUMN,
    FILTER_MARGIN_S,
    SENSOR_COLUMNS,
    START_COLUMN,
    SUBJECT_COLUMN,
    TIMESTAMP_COLUMN,
)
from src.database import DECISIONS, annotations, get_annotated_windows, oracle, predictions, windows
from src.features import compute_features, extract_features_to_parquet, get_features_dir
from src.ingest import METADATA_COLUMNS, read_window_metadata, register_windows
from src.prelabel import load_champion, predict_probabilities, prelabel_dataset
from src.preprocessing import preprocess, preprocess_recording_to_parquet
from src.split import load_split

logger = logging.getLogger(__name__)
# The metrics of this replica, which Prometheus scrapes from /metrics.
REQUESTS = Counter("har_http_requests", "HTTP requests by route and status code.", ["method", "route", "status"])
LATENCY = Histogram("har_http_request_duration_seconds", "Time to answer an HTTP request.", ["route"])
MODEL_VERSION = Gauge("har_model_version", "Version of the champion that this replica serves, 0 before it has one.")
PREDICTED = Counter("har_predicted_windows", "Windows predicted by /predict, by predicted activity.", ["activity"])
CONFIDENCE = Histogram(
    "har_prediction_confidence", "Confidence of the windows predicted by /predict.", buckets=[0.5, 0.7, 0.8, 0.9, 0.95]
)
DECISIONS_MADE = Counter("har_annotations", "Decisions of the annotators.", ["dataset", "decision"])


def refresh_champion(app: FastAPI):
    """
    Loads the champion when the alias points to another version than the loaded model. The new model is loaded
    completely before it replaces the old one, and when loading fails the old one stays, so requests always get a
    whole model.
    """
    try:
        champion = load_champion(app.state.settings.window_s, app.state.champion)
    except Exception:
        # Without any model the API still runs, so /health answers, while /ready and /predict report that it is missing.
        logger.exception("Could not load the champion.")
        return
    if champion is not app.state.champion:
        logger.info(f"Loaded version {champion.version} of the champion.")
        app.state.champion = champion
        MODEL_VERSION.set(champion.version)


async def poll_champion(app: FastAPI):
    """Checks the champion alias every champion_poll_s seconds, so every replica picks up a promotion by itself."""
    while True:
        await asyncio.sleep(app.state.settings.champion_poll_s)
        # Loading a model blocks, so it runs in a thread while the API keeps answering requests.
        await asyncio.to_thread(refresh_champion, app)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before yield) and once at shutdown (after yield)."""
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    app.state.settings = settings
    app.state.engine = create_engine(settings.database_url, pool_pre_ping=True)
    app.state.champion = None
    refresh_champion(app)
    polling = asyncio.create_task(poll_champion(app))
    yield
    polling.cancel()
    app.state.engine.dispose()


app = FastAPI(title="Activity annotation platform", lifespan=lifespan)

Dataset = Literal[DATASETS]


class Sample(BaseModel):
    """The timestamp has no time zone."""

    timestamp: NaiveDatetime
    back_x: float
    back_y: float
    back_z: float
    thigh_x: float
    thigh_y: float
    thigh_z: float


class Fragment(BaseModel):
    """A raw fragment at 50 Hz or a multiple of it. Longer recordings go through the upload instead."""

    # The upper bound (10 minutes at 100 Hz) keeps one request from using all the memory of the API.
    samples: list[Sample] = Field(min_length=2, max_length=60_000)


class Annotation(BaseModel):
    """The decision of an annotator about one window, given the suggestion of shown_model_version."""

    window_id: int
    annotator: str = Field(min_length=1, max_length=64)
    decision: Literal[DECISIONS]
    activity: Literal[ACTIVITIES] | None = None
    shown_model_version: int | None = None

    @model_validator(mode="after")
    def _check_activity(self) -> "Annotation":
        if (self.activity is None) != (self.decision == "cant_tell"):
            raise ValueError("accept and relabel need an activity, cant_tell has none.")
        return self


@app.middleware("http")
async def measure(request, call_next):
    """
    Counts every request and its duration, by route: the path template (/recordings/{dataset}) instead of the path,
    so the number of label values stays small. A request that crashes counts as a 500.
    """
    start, status = time.perf_counter(), 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "unknown"
        REQUESTS.labels(request.method, path, status).inc()
        LATENCY.labels(path).observe(time.perf_counter() - start)


@app.exception_handler(OperationalError)
def database_unreachable(request, error):
    """Every endpoint that cannot reach the database answers 503 (try again later) instead of crashing with a 500."""
    return JSONResponse({"detail": "The database is not reachable."}, status_code=503)


def get_champion():
    if app.state.champion is None:
        raise HTTPException(503, "The model is not loaded.")
    return app.state.champion


@app.get("/health")
def health():
    return {"status": "ok", "env": app.state.settings.env}


@app.get("/ready")
def ready():
    """The champion is loaded and the annotation store is reachable."""
    champion = get_champion()
    try:
        with app.state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError:
        raise HTTPException(503, "The database is not reachable.") from None
    return {"status": "ready", "model_version": champion.version}


@app.get("/metrics")
def metrics():
    """The metrics of this replica, for Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(fragment: Fragment):
    """
    The activity of every window of the fragment, with its confidence and the probability of every activity. Like a
    recording, the fragment is split into blocks at its gaps, and only windows at least FILTER_MARGIN_S from a block
    edge get a prediction.
    """
    champion = get_champion()
    window_s = app.state.settings.window_s
    recording = pl.DataFrame([sample.model_dump() for sample in fragment.samples]).sort(TIMESTAMP_COLUMN)
    try:
        features = compute_features(preprocess(recording, subject="fragment"), window_s)
    except ValueError as error:  # a sample rate that is not a multiple of 50 Hz
        raise HTTPException(422, str(error)) from None
    if features.is_empty():
        raise HTTPException(422, f"The fragment needs at least {window_s + 2 * FILTER_MARGIN_S:g} s without gaps.")
    predicted = features.select(START_COLUMN, END_COLUMN).hstack(predict_probabilities(champion.model, features))
    for activity, confidence in predicted.select("predicted", "confidence").iter_rows():
        PREDICTED.labels(activity).inc()
        CONFIDENCE.observe(confidence)
    return {"model_version": champion.version, "windows": predicted.to_dicts()}


@app.post("/recordings/{dataset}", status_code=201)
def upload_recording(dataset: Dataset, file: UploadFile):
    """
    Adds the recording of a new subject (a CSV file named after the subject, as in the datasets) to the pool, and
    pre-labels its windows right away, so they can be annotated. Labels in the file go to the oracle.
    """
    champion = get_champion()
    settings = app.state.settings
    subject = Path(file.filename).stem
    with app.state.engine.connect() as connection:
        query = select(windows.c.window_id).where(windows.c.dataset == dataset, windows.c[SUBJECT_COLUMN] == subject)
        if connection.execute(query.limit(1)).first():
            raise HTTPException(409, f"{subject} of {dataset} is already registered.")

    raw_path = settings.raw_data_dir / dataset / f"{subject}.csv"
    interim_dir = settings.interim_data_dir / dataset
    features_dir = get_features_dir(settings.features_data_dir, settings.window_s, dataset)
    for directory in [raw_path.parent, interim_dir, features_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    with raw_path.open("wb") as raw_file:
        shutil.copyfileobj(file.file, raw_file)
    try:
        interim_path = preprocess_recording_to_parquet(raw_path, interim_dir)
        features_path = extract_features_to_parquet(interim_path, features_dir, settings.window_s)
    except (ValueError, pl.exceptions.PolarsError) as error:  # a missing column, a bad timestamp or sample rate
        raw_path.unlink()
        raise HTTPException(422, f"{file.filename}: {error}") from None

    metadata = pl.read_parquet(features_path, columns=METADATA_COLUMNS).with_columns(split=pl.lit("pool"))
    if metadata.is_empty():
        raise HTTPException(422, f"{file.filename} has no part without gaps long enough for one window.")
    registered = register_windows(app.state.engine, dataset, metadata)
    predicted = prelabel_dataset(app.state.engine, champion, features_dir, dataset)
    return {"subject": subject, "windows": registered, "predicted": predicted, "model_version": champion.version}


@app.delete("/recordings/{dataset}/{subject}")
def delete_recording(dataset: Dataset, subject: str):
    """
    Removes an uploaded recording completely: its windows with their predictions, annotations and oracle labels, in one
    transaction, and then its files. The subjects of the split cannot be removed: training and evaluation need them.
    """
    settings = app.state.settings
    if subject in load_split(settings.split_file)[dataset].get_sets():
        raise HTTPException(409, f"{subject} is part of the split of {dataset} and cannot be removed.")
    is_recording = (windows.c.dataset == dataset) & (windows.c[SUBJECT_COLUMN] == subject)
    with app.state.engine.begin() as connection:
        for table in [annotations, predictions, oracle]:
            connection.execute(
                delete(table).where(table.c.window_id.in_(select(windows.c.window_id).where(is_recording)))
            )
        removed = connection.execute(delete(windows).where(is_recording)).rowcount
    for path in [
        settings.raw_data_dir / dataset / f"{subject}.csv",
        settings.interim_data_dir / dataset / f"{subject}.parquet",
        get_features_dir(settings.features_data_dir, settings.window_s, dataset) / f"{subject}.parquet",
    ]:
        path.unlink(missing_ok=True)
    if not removed:
        raise HTTPException(404, f"{subject} of {dataset} is not registered.")
    return {"subject": subject, "windows": removed}


@app.get("/tasks/next")
def next_task(dataset: Dataset, strategy: Literal["uncertainty", "random"] = "uncertainty"):
    """
    A pool window that nobody has annotated yet, with the suggestion of the champion and the signals to show:
    the window with the lowest confidence (uncertainty sampling) or a random one (the baseline).
    """
    champion = get_champion()
    is_annotated = exists().where(annotations.c.window_id == windows.c.window_id)
    query = (
        select(
            windows.c.window_id,
            windows.c[SUBJECT_COLUMN],
            windows.c[START_COLUMN],
            windows.c[END_COLUMN],
            predictions.c.predicted,
            predictions.c.confidence,
            predictions.c.probabilities,
        )
        .join(predictions, predictions.c.window_id == windows.c.window_id)
        .where(
            windows.c.dataset == dataset,
            windows.c.split == "pool",
            predictions.c.model_version == champion.version,
            ~is_annotated,
        )
        .order_by(predictions.c.confidence, windows.c.window_id)
    )
    with app.state.engine.connect() as connection:
        if strategy == "random":
            count = connection.execute(select(func.count()).select_from(query.subquery())).scalar_one()
            query = query.offset(random.randrange(count)) if count else query
        task = connection.execute(query.limit(1)).mappings().first()
    if task is None:
        raise HTTPException(404, f"No windows of {dataset} left to annotate.")

    path = app.state.settings.interim_data_dir / dataset / f"{task[SUBJECT_COLUMN]}.parquet"
    signals = (
        pl.scan_parquet(path)
        .filter(pl.col(TIMESTAMP_COLUMN).is_between(task[START_COLUMN], task[END_COLUMN]))
        .select(*SENSOR_COLUMNS)
        .collect()
    )
    return {**task, "model_version": champion.version, "signals": signals.to_dict(as_series=False)}


@app.post("/annotations", status_code=201)
def annotate(annotation: Annotation):
    """Stores the decision. Each annotator decides a max of once per window."""
    try:
        with app.state.engine.begin() as connection:
            result = connection.execute(insert(annotations), annotation.model_dump())
            query = select(windows.c.dataset).where(windows.c.window_id == annotation.window_id)
            dataset = connection.execute(query).scalar_one()
    except IntegrityError:
        raise HTTPException(409, "The window does not exist, or the annotator already annotated it.") from None
    DECISIONS_MADE.labels(dataset, annotation.decision).inc()
    return {"annotation_id": result.inserted_primary_key[0]}
    return {"annotation_id": result.inserted_primary_key[0]}


EXPORT_COLUMNS = [SUBJECT_COLUMN, START_COLUMN, END_COLUMN, ACTIVITY_COLUMN, "split", "source", "annotator"]


@app.get("/export")
def export(dataset: Dataset, labels: Literal["all", "dataset", "annotations"] = "all"):
    """
    The labelled windows of the dataset as a CSV file, with the source of each label: the labels of the dataset itself
    (of the seed and test subjects), the activities that annotators accepted or relabelled, or both. The hidden labels
    of the pool (the oracle) are never exported.
    """
    frames = []
    if labels != "annotations":
        settings = app.state.settings
        features_dir = get_features_dir(settings.features_data_dir, settings.window_s, dataset)
        original = read_window_metadata(features_dir, load_split(settings.split_file)[dataset])
        original = original.filter(pl.col("split").is_in(["seed", "test"]), pl.col(ACTIVITY_COLUMN).is_not_null())
        frames.append(original.with_columns(source=pl.lit("dataset"), annotator=pl.lit(None, pl.String)))
    if labels != "dataset":
        with app.state.engine.connect() as connection:
            frames.append(get_annotated_windows(connection, dataset).with_columns(source=pl.lit("annotation")))
    exported = pl.concat([frame.select(EXPORT_COLUMNS) for frame in frames])
    headers = {"Content-Disposition": f'attachment; filename="{dataset}_{labels}.csv"'}
    return Response(exported.write_csv(), media_type="text/csv", headers=headers)


@app.get("/")
def annotation_page():
    return FileResponse(Path(__file__).with_name("annotate.html"))
