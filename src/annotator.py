"""
The simulated annotator: annotates pool windows through the public API, as a human would, but decides with the true
activity from the oracle.
"""

import argparse
import logging
from collections import Counter

import httpx2
from sqlalchemy import Engine, create_engine, select

from src.config import get_settings
from src.constants import DATASETS, PURITY_THRESHOLDS
from src.database import oracle

logger = logging.getLogger(__name__)

# A window with less of its main activity is a transition that a human cannot label with confidence either.
CANT_TELL_PURITY = PURITY_THRESHOLDS[1]


def annotate(client: httpx2.Client, engine: Engine, dataset: str, strategy: str, count: int, annotator: str) -> Counter:
    """Annotates up to count windows (fewer when the pool runs out) and returns how often it made each decision."""
    decisions = Counter()
    for _ in range(count):
        response = client.get("/tasks/next", params={"dataset": dataset, "strategy": strategy})
        if response.status_code == 404:
            break
        response.raise_for_status()
        task = response.json()
        with engine.connect() as connection:
            truth = connection.execute(select(oracle).where(oracle.c.window_id == task["window_id"])).first()

        if truth is None or truth.purity < CANT_TELL_PURITY:
            decision, activity = "cant_tell", None
        else:
            decision, activity = ("accept" if truth.activity == task["predicted"] else "relabel"), truth.activity
        annotation = {
            "window_id": task["window_id"],
            "annotator": annotator,
            "decision": decision,
            "activity": activity,
            "shown_model_version": task["model_version"],
        }
        client.post("/annotations", json=annotation).raise_for_status()
        decisions[decision] += 1
    return decisions


def main():
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="har70plus")
    parser.add_argument("--strategy", choices=["uncertainty", "random"], default="uncertainty")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--annotator", default="simulated")
    args = parser.parse_args()
    settings = get_settings()
    with httpx2.Client(base_url=settings.api_url, timeout=60) as client:
        decisions = annotate(
            client, create_engine(settings.database_url), args.dataset, args.strategy, args.count, args.annotator
        )
    logger.info(f"Annotated {decisions.total()} windows of {args.dataset}: {dict(decisions)}")


if __name__ == "__main__":
    main()
