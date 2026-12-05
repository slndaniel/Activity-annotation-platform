import polars as pl

from src.storage import write_parquet_atomically


def test_write_parquet_atomically_writes_the_frame_and_no_temporary_file(tmp_path):
    frame = pl.DataFrame({"back_x": [-1.0, -0.9]})

    write_parquet_atomically(frame, tmp_path / "S000.parquet")

    assert pl.read_parquet(tmp_path / "S000.parquet").equals(frame)
    assert [path.name for path in tmp_path.iterdir()] == ["S000.parquet"]
