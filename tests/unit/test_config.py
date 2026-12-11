from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings


def test_settings_defaults_to_dev(monkeypatch):
    monkeypatch.delenv("HAR_ENV", raising=False)

    assert Settings().env == "dev"


def test_settings_are_overridden_by_environment_variables(monkeypatch):
    monkeypatch.setenv("HAR_ENV", "acc")
    monkeypatch.setenv("HAR_RAW_DATA_DIR", "/data/raw")

    settings = Settings()

    assert settings.env == "acc"
    assert settings.raw_data_dir == Path("/data/raw")


def test_settings_reject_unknown_environment(monkeypatch):
    monkeypatch.setenv("HAR_ENV", "staging")

    with pytest.raises(ValidationError):
        Settings()


def test_production_refuses_the_development_database_password(monkeypatch):
    monkeypatch.setenv("HAR_ENV", "prod")

    with pytest.raises(ValidationError, match="own database password"):
        Settings()

    monkeypatch.setenv("HAR_DATABASE_URL", "mysql+pymysql://har:secret@db:3306/annotations")
    assert Settings().env == "prod"


def test_get_settings_returns_one_shared_instance():
    assert get_settings() is get_settings()
