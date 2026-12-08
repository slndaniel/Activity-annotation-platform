"""
The whole platform on mock recordings against MySQL: preprocessing, features, registration, the initial champion,
pre-labelling, annotating through the API, the export and a retraining. Then an upload and its removal.
"""

import mlflow
import polars as pl
from mlflow import MlflowClient
from sqlalchemy import func, select

from src.annotator import annotate
from src.config import Settings
from src.constants import CHAMPION_ALIAS, MODEL_NAME
from src.database import annotations, oracle, predictions, windows
from src.features import extract_dataset_features, get_features_dir
from src.ingest import read_window_metadata, register_windows
from src.prelabel import load_champion, prelabel_dataset
from src.preprocessing import preprocess_dataset
from src.retrain import retrain
from src.split import load_split
from src.training import load_windows, train_model


def _count(engine, table, *conditions) -> int:
    with engine.connect() as connection:
        return connection.execute(select(func.count()).select_from(table).where(*conditions)).scalar_one()


def test_the_platform_from_recordings_to_a_retrained_model(mysql, tmp_path, tracking_dir, api_client, write_recording):
    data = tmp_path / "data"
    split_file = tmp_path / "split.yaml"
    split_file.write_text("harth:\n  seed: [S101]\n  pool: [S102]\n  test: [S103]\n")
    split = load_split(split_file)
    for seed, subject in enumerate(["S101", "S102", "S103"]):
        write_recording(data / "raw/harth" / f"{subject}.csv", seed)

    # The batch pipeline: preprocessing, features and the registration of the windows.
    preprocess_dataset(data / "raw/harth", data / "interim/harth", num_workers=2)
    features_dir = get_features_dir(data / "features", 5, "harth")
    extract_dataset_features(data / "interim/harth", features_dir, 5, num_workers=2)
    registered = register_windows(mysql, "harth", read_window_metadata(features_dir, split["harth"]))
    pool = _count(mysql, windows, windows.c.split == "pool")
    assert registered == 3 * pool
    assert _count(mysql, oracle) == pool

    # The initial champion, trained on the seed subject, pre-labels every window.
    mlflow.set_experiment("final-model")
    with mlflow.start_run():
        mlflow.log_params({"window_s": 5, "min_purity": 0.8})
        model = train_model(load_windows(features_dir, ["S101"]), min_purity=0.8, n_estimators=20, n_jobs=1)
        mlflow.xgboost.log_model(model, name="model", registered_model_name=MODEL_NAME)
    MlflowClient().set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, 1)
    champion = load_champion(5)
    assert prelabel_dataset(mysql, champion, features_dir, "harth") == registered

    # The simulated annotator annotates the whole pool through the API, and the export has the labels.
    url = mysql.url.render_as_string(hide_password=False)
    with api_client(champion, url, split_file=split_file) as client:
        decisions = annotate(client, mysql, "harth", "uncertainty", count=1000, annotator="simulated")
        exported = pl.read_csv(client.get("/export", params={"dataset": "harth"}).content)
    assert decisions.total() == pool
    # The mock activities are easy to tell apart, so the champion is mostly right.
    assert decisions["accept"] > decisions["relabel"]
    labelled = decisions["accept"] + decisions["relabel"]
    seed_and_test = read_window_metadata(features_dir, split["harth"]).filter(
        pl.col("split") != "pool", pl.col("activity").is_not_null()
    )
    assert exported["source"].value_counts(sort=True).rows() == [
        ("dataset", seed_and_test.height),
        ("annotation", labelled),
    ]

    # The retraining trains a candidate on the seed and the annotated windows, and registers it.
    settings = Settings(features_data_dir=data / "features", window_s=5, n_estimators=20, retrain_min_annotations=1)
    assert retrain(mysql, settings, split) is not None
    candidate = MlflowClient().get_model_version(MODEL_NAME, "2")
    assert MlflowClient().get_run(candidate.run_id).data.params["annotated_windows"] == str(labelled)


def test_an_upload_and_its_removal(mysql, api_client, fake_champion, recording_csv, tmp_path):
    url = mysql.url.render_as_string(hide_password=False)
    with api_client(fake_champion, url) as client:
        uploaded = client.post("/recordings/harth", files={"file": ("S100.csv", recording_csv(17, lambda second: 7))})
        task = client.get("/tasks/next", params={"dataset": "harth"}).json()
        # MySQL checks the foreign key, which SQLite does not: an annotation of an unknown window is refused.
        unknown = client.post("/annotations", json={"window_id": 999, "annotator": "a", "decision": "cant_tell"})
        client.post("/annotations", json={"window_id": task["window_id"], "annotator": "a", "decision": "cant_tell"})
        removed = client.delete("/recordings/harth/S100")

    assert uploaded.json()["windows"] == 4
    assert [len(values) for values in task["signals"].values()] == [250] * 6
    assert unknown.status_code == 409
    assert removed.json() == {"subject": "S100", "windows": 4}
    assert [_count(mysql, table) for table in [windows, predictions, oracle, annotations]] == [0, 0, 0, 0]
    assert not list((tmp_path / "data").rglob("S100.*"))
