"""
Registers the windows of each dataset in the annotation store. The true activities of the pool windows go to the
oracle table, so the platform treats them as unlabelled until they are annotated.
"""

import logging
from pathlib import Path

import polars as pl
from sqlalchemy import Engine, create_engine, insert

from src.config import get_settings
from src.constants import (
    ACTIVITY_COLUMN,
    BLOCK_COLUMN,
    DATASETS,
    END_COLUMN,
    PURITY_COLUMN,
    START_COLUMN,
    SUBJECT_COLUMN,
)
from src.database import create_tables, get_window_ids, oracle, windows
from src.features import get_features_dir
from src.split import DatasetSplit, load_split

logger = logging.getLogger(__name__)

METADATA_COLUMNS = [SUBJECT_COLUMN, BLOCK_COLUMN, START_COLUMN, END_COLUMN, ACTIVITY_COLUMN, PURITY_COLUMN]


def read_window_metadata(features_dir: Path, split: DatasetSplit) -> pl.DataFrame:
    """
    The metadata of the windows in all feature files of features_dir, with the set (seed, pool or test) of their
    subject. Raises ValueError for a subject that is not in the split.
    """
    metadata = pl.concat(
        [pl.read_parquet(path, columns=METADATA_COLUMNS) for path in sorted(features_dir.glob("*.parquet"))]
    )
    sets = split.get_sets()
    unknown = sorted(set(metadata[SUBJECT_COLUMN]) - sets.keys())
    if unknown:
        raise ValueError(f"The subjects {unknown} are not in the split.")
    return metadata.with_columns(split=pl.col(SUBJECT_COLUMN).replace_strict(sets))


def register_windows(engine: Engine, dataset: str, features_dir: Path, split: DatasetSplit) -> int:
    """
    Registers the windows of the dataset that are not registered yet, and the activity and purity of the new labelled
    pool windows in the oracle. Returns the number of new windows.

    Everything happens in one transaction: after a failure no window is registered, and running it again registers all.
    """
    metadata = read_window_metadata(features_dir, split).with_columns(dataset=pl.lit(dataset))
    with engine.begin() as connection:
        new = metadata.join(get_window_ids(connection, dataset), on=[SUBJECT_COLUMN, START_COLUMN], how="anti")
        if new.is_empty():
            return 0
        columns = ["dataset", SUBJECT_COLUMN, BLOCK_COLUMN, START_COLUMN, END_COLUMN, "split"]
        connection.execute(insert(windows), new.select(columns).to_dicts())

        # The new rows only got their window_id in the database, so read them back to link the oracle rows.
        labelled_pool = new.filter(pl.col("split") == "pool", pl.col(ACTIVITY_COLUMN).is_not_null())
        if not labelled_pool.is_empty():
            labelled_pool = labelled_pool.join(get_window_ids(connection, dataset), on=[SUBJECT_COLUMN, START_COLUMN])
            connection.execute(
                insert(oracle), labelled_pool.select("window_id", ACTIVITY_COLUMN, PURITY_COLUMN).to_dicts()
            )
    return new.height


def main():
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    engine = create_engine(settings.database_url)
    create_tables(engine)
    split = load_split(settings.split_file)
    for dataset in DATASETS:
        features_dir = get_features_dir(settings.features_data_dir, settings.window_s, dataset)
        count = register_windows(engine, dataset, features_dir, split[dataset])
        logger.info(f"Registered {count} new windows of {dataset}.")


if __name__ == "__main__":
    main()
