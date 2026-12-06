"""The division of the subjects of each dataset into seed, pool and test subjects (configs/split.yaml)."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter, model_validator


class DatasetSplit(BaseModel):
    """
    The subjects of one dataset: seed subjects train the first model, pool subjects are labelled through annotation and
    test subjects are only used for evaluation. A subject belongs to at most one of them.
    """

    # The HAR70+ subjects are numbers (501, 502, ...), which YAML reads as integers.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    seed: list[str] = []
    pool: list[str] = []
    test: list[str] = []

    @model_validator(mode="after")
    def _check_subjects_are_in_one_set(self) -> "DatasetSplit":
        subjects = [*self.seed, *self.pool, *self.test]
        duplicates = sorted({subject for subject in subjects if subjects.count(subject) > 1})
        if duplicates:
            raise ValueError(f"The subjects {duplicates} are in more than one set.")
        return self

    def get_sets(self) -> dict[str, str]:
        """The set (seed, pool or test) of every subject."""
        return {subject: name for name in ("seed", "pool", "test") for subject in getattr(self, name)}


def load_split(path: Path) -> dict[str, DatasetSplit]:
    """Reads the split file, which maps each dataset to its DatasetSplit."""
    return TypeAdapter(dict[str, DatasetSplit]).validate_python(yaml.safe_load(path.read_text()))
