"""
The batch pipeline of the platform, every hour: register the windows of new feature files, retrain when enough windows
have been annotated, and pre-label every window with the (possibly new) champion.

Every task runs the image of the platform, so Airflow needs none of its dependencies. The tasks are idempotent, so a
retry or a rerun is safe.
"""

import os
from datetime import datetime, timedelta

from airflow.providers.docker.operators.docker import DockerOperator
from airflow.sdk import DAG
from docker.types import Mount

PROJECT_DIR = os.environ["HAR_PROJECT_DIR"]
SETTINGS = {name: value for name, value in os.environ.items() if name.startswith("HAR_")}


def platform_task(module: str) -> DockerOperator:
    """A task that runs python -m src.<module> in a new container of the platform image."""
    return DockerOperator(
        task_id=module,
        image="har-platform",
        command=f"python -m src.{module}",
        docker_url="unix://var/run/docker.sock",
        network_mode="har-platform",
        environment=SETTINGS,
        mounts=[
            Mount(target="/app/data", source=f"{PROJECT_DIR}/data", type="bind"),
            Mount(target=PROJECT_DIR, source=PROJECT_DIR, type="bind", read_only=True),
        ],
        mount_tmp_dir=False,
        auto_remove="success",
        # A low CPU priority: training still uses every idle core, but Airflow, the API and Docker's DNS go first.
        cpus=0.25,
    )


with DAG(
    "annotation_platform",
    schedule="@hourly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    # One run at a time: two retrainings at once would train the same candidate twice.
    max_active_runs=1,
    is_paused_upon_creation=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
):
    platform_task("ingest") >> platform_task("retrain") >> platform_task("prelabel")
