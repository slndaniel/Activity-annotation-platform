from pathlib import Path
from unittest import mock

import polars as pl
import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from src import ingest
from src.config import Settings
from src.database import oracle, windows
from src.ingest import read_window_metadata, register_windows
from src.split import DatasetSplit

SPLIT = DatasetSplit(seed=["S012"], pool=["S006"], test=["S015"])


def _read(engine, table) -> pl.DataFrame:
    with engine.connect() as connection:
        return pl.DataFrame([row._asdict() for row in connection.execute(select(table))])


def test_read_window_metadata_adds_the_set_of_each_subject(tmp_path, write_features):
    write_features(tmp_path, "S012", ["walking", "sitting"])
    write_features(tmp_path, "S006", ["lying"])

    metadata = read_window_metadata(tmp_path, SPLIT)

    assert metadata.columns == ["subject", "block", "start", "end", "activity", "purity", "split"]
    assert metadata.select("subject", "split").rows() == [("S006", "pool"), ("S012", "seed"), ("S012", "seed")]


def test_read_window_metadata_puts_an_uploaded_subject_in_the_pool(tmp_path, write_features):
    write_features(tmp_path, "S099", ["walking"])

    assert read_window_metadata(tmp_path, SPLIT)["split"].to_list() == ["pool"]


def test_register_windows_hides_the_activities_of_the_pool_in_the_oracle(engine, tmp_path, write_features):
    write_features(tmp_path, "S012", ["walking", "sitting"])
    write_features(tmp_path, "S006", ["lying", "cycling", None])

    count = register_windows(engine, "harth", read_window_metadata(tmp_path, SPLIT))

    registered = _read(engine, windows)
    assert count == 5
    assert "activity" not in registered.columns
    assert registered.filter(pl.col("split") == "pool").height == 3
    # The oracle holds the labelled pool windows only
    hidden = _read(engine, oracle).join(registered, on="window_id").sort("window_id")
    assert hidden.select("subject", "activity").rows() == [("S006", "lying"), ("S006", "cycling")]


def test_register_windows_twice_registers_only_the_new_windows(engine, tmp_path, write_features):
    write_features(tmp_path, "S012", ["walking", "sitting"])
    register_windows(engine, "harth", read_window_metadata(tmp_path, SPLIT))
    write_features(tmp_path, "S006", ["lying"])

    count = register_windows(engine, "harth", read_window_metadata(tmp_path, SPLIT))

    assert count == 1
    assert _read(engine, windows).height == 3
    assert register_windows(engine, "harth", read_window_metadata(tmp_path, SPLIT)) == 0


def test_register_windows_registers_nothing_when_it_fails(engine, tmp_path, write_features):
    write_features(tmp_path, "S012", ["walking"])
    # A pool window without purity cannot go into the oracle, which makes the transaction fail halfway.
    write_features(tmp_path, "S006", ["lying"])
    pl.read_parquet(tmp_path / "S006.parquet").with_columns(purity=pl.lit(None, dtype=pl.Float64)).write_parquet(
        tmp_path / "S006.parquet"
    )

    with pytest.raises(IntegrityError, match="purity"):
        register_windows(engine, "harth", read_window_metadata(tmp_path, SPLIT))

    assert _read(engine, windows).is_empty()


def test_main_registers_every_dataset(monkeypatch, tmp_path):
    split_file = tmp_path / "split.yaml"
    split_file.write_text("harth:\n  seed: [S012]\nhar70plus:\n  test: [501]\n")
    settings = Settings(
        features_data_dir=Path("features"),
        split_file=split_file,
        window_s=5,
        database_url=f"sqlite:///{tmp_path.as_posix()}/annotations.db",
    )
    monkeypatch.setattr(ingest, "get_settings", lambda: settings)

    with (
        mock.patch.object(ingest, "read_window_metadata") as read_mock,
        mock.patch.object(ingest, "register_windows", return_value=0) as register_mock,
    ):
        ingest.main()

    assert [call.args[1] for call in register_mock.call_args_list] == ["harth", "har70plus"]
    read_mock.assert_any_call(Path("features/window_5s/har70plus"), DatasetSplit(test=["501"]))
