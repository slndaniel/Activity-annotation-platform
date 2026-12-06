import pytest
from pydantic import ValidationError

from src.split import load_split


def test_load_split_reads_the_subjects_of_every_dataset(tmp_path):
    path = tmp_path / "split.yaml"
    path.write_text("harth:\n  seed: [S012, S013]\n  test: [S015]\nhar70plus:\n  pool: [501]\n")

    split = load_split(path)

    assert split["harth"].seed == ["S012", "S013"]
    assert split["harth"].pool == []
    assert split["harth"].test == ["S015"]
    assert split["har70plus"].pool == ["501"]


def test_load_split_rejects_a_subject_in_two_sets(tmp_path):
    path = tmp_path / "split.yaml"
    path.write_text("harth:\n  seed: [S012, S013]\n  test: [S013]\n")

    with pytest.raises(ValidationError, match="S013"):
        load_split(path)


def test_get_sets_gives_the_set_of_every_subject(tmp_path):
    path = tmp_path / "split.yaml"
    path.write_text("harth:\n  seed: [S012]\n  pool: [S006]\n  test: [S015]\n")

    assert load_split(path)["harth"].get_sets() == {"S012": "seed", "S006": "pool", "S015": "test"}
