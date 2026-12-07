"""
The HTTP API: online predictions for a short sensor fragment, and the health checks that Kubernetes uses.

/predict runs the same preprocessing, windowing and feature code as the batch pipeline, so a window gets the same
prediction online as in the pre-labels.
"""

import logging
from contextlib import asynccontextmanager

import mlflow
import polars as pl
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, NaiveDatetime
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

from src.config import get_settings
from src.constants import END_COLUMN, FILTER_MARGIN_S, START_COLUMN, TIMESTAMP_COLUMN
from src.features import compute_features
from src.prelabel import load_champion, predict_probabilities
from src.preprocessing import preprocess

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at startup (before yield) and once at shutdown (after yield)."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    app.state.window_s = settings.window_s
    app.state.engine = create_engine(settings.database_url, pool_pre_ping=True)
    try:
        app.state.champion = load_champion(settings.window_s)
    except Exception:
        # The API still starts, so /health answers, but /ready and /predict report that there is no model.
        logger.exception("Could not load the champion.")
        app.state.champion = None
    yield
    app.state.engine.dispose()


app = FastAPI(title="Activity annotation platform", lifespan=lifespan)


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
    """A raw fragment at 50 Hz or a multiple of it. Longer recordings go through the dataset upload instead."""

    # The upper bound (10 minutes at 100 Hz) keeps one request from using all the memory of the API.
    samples: list[Sample] = Field(min_length=2, max_length=60_000)


def get_champion():
    if app.state.champion is None:
        raise HTTPException(503, "The model is not loaded.")
    return app.state.champion


@app.get("/health")
def health():
    return {"status": "ok"}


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


@app.post("/predict")
def predict(fragment: Fragment):
    """
    The activity of every window of the fragment, with its confidence and the probability of every activity. Like a
    recording, the fragment is split into blocks at its gaps, and only windows at least FILTER_MARGIN_S from a block
    edge get a prediction.
    """
    champion = get_champion()
    recording = pl.DataFrame([sample.model_dump() for sample in fragment.samples]).sort(TIMESTAMP_COLUMN)
    try:
        features = compute_features(preprocess(recording, subject="fragment"), app.state.window_s)
    except ValueError as error:  # a sample rate that is not a multiple of 50 Hz
        raise HTTPException(422, str(error)) from None
    if features.is_empty():
        minimum_s = app.state.window_s + 2 * FILTER_MARGIN_S
        raise HTTPException(422, f"The fragment needs at least {minimum_s:g} s of samples without gaps.")
    windows = features.select(START_COLUMN, END_COLUMN).hstack(predict_probabilities(champion.model, features))
    return {"model_version": champion.version, "windows": windows.to_dicts()}
