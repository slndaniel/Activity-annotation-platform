from pathlib import Path

import polars as pl


def write_parquet_atomically(frame: pl.DataFrame, path: Path):
    """
    Writes frame to path, first under a temporary name and then renamed, so a crash never leaves a half-written file.
    """
    temporary_path = path.with_suffix(".tmp")
    frame.write_parquet(temporary_path)
    temporary_path.replace(path)
