"""Settings that differ per environment. Override with HAR_<>"""

from functools import cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HAR_")

    env: Literal["dev", "test", "acc", "prod"] = "dev"
    raw_data_dir: Path = Path("data/raw")
    interim_data_dir: Path = Path("data/interim")
    features_data_dir: Path = Path("data/features")
    split_file: Path = Path("configs/split.yaml")
    num_workers: int = 4
    n_estimators: int = 200
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    # The window length of the platform, the champion must use the same length.
    window_s: float = 5
    # The annotation store. The default is the MySQL container of docker-compose.yml with its development password.
    database_url: str = "mysql+pymysql://har:har@localhost:3306/annotations"
    # The API that the simulated annotator uses.
    api_url: str = "http://localhost:8000"
    retrain_min_annotations: int = 100
    # How often the API checks whether the champion alias moved to another model version.
    champion_poll_s: float = 60
    # Where the batch jobs push their metrics for Prometheus.
    pushgateway_url: str | None = None

    @model_validator(mode="after")
    def check_production(self):
        """Production must not run with the development password of the annotation store."""
        if self.env == "prod" and "har:har@" in self.database_url:
            raise ValueError("Production needs its own database password in HAR_DATABASE_URL.")
        return self


@cache
def get_settings() -> Settings:
    return Settings()
