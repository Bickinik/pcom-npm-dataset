"""Prediction service for the automated competition rounds.

    uvicorn model.service:app --host 0.0.0.0 --port 8000

The competition software calls POST /predict with two URLs. The service answers at once,
then downloads the test records (CSV, one package), predicts, and uploads a CSV with one
record of target columns. GET /health tells the caller that the service is up.
Protocol and field names follow https://github.com/riehlegroup/pcom-course-setup.

If the full prediction fails (for example an unreadable cell in a column other than the
advisory history), the model's rate rule on the GHSA history columns alone is used. If that
fails too (download, unreadable records), "no new advisories" is uploaded (counts 0, or
probabilities of no advisory 1): a fair default, and better than no upload.

Environment: PCOM_MODEL = path of the model file (default: model/round4_model.json),
PCOM_ROUNDS_DIR = where the test records of each round are kept (default: rounds/ next to
model/). See model/predict.py.
"""
from __future__ import annotations

import csv
import io
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import lightgbm  # noqa: F401  (imported here so the first request does not pay for it)
import requests
from fastapi import BackgroundTasks, FastAPI
from pydantic import BaseModel

from .features import SEVERITIES, group_by_package
from .models import load_model, output_values
from .predict import history_rule, predict_packages

log = logging.getLogger("service")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

ALL_SEVERITIES = SEVERITIES + ["unknown"]
TARGETS = [f"target_ghsa_{sev}_count_90d" for sev in ALL_SEVERITIES]
MODEL_PATH = Path(os.environ.get("PCOM_MODEL")
                  or Path(__file__).resolve().parent / "round4_model.json")
MODEL = load_model(MODEL_PATH)
ROUNDS_DIR = Path(os.environ.get("PCOM_ROUNDS_DIR")
                  or Path(__file__).resolve().parent.parent / "rounds")
TIMEOUT = 30

app = FastAPI(title="PCOM npm advisory prediction")


class EvaluationBody(BaseModel):
    testdata_download_endpoint: str
    prediction_upload_endpoint: str


def predict_values(records_csv: str) -> dict[str, float]:
    """Records of one package as CSV text -> {target column: value to hand in}."""
    groups = group_by_package(list(csv.DictReader(io.StringIO(records_csv))))
    if not groups:
        raise ValueError("no records in the input")
    name = max(groups, key=lambda n: len(groups[n]))
    if len(groups) > 1:  # one record is expected back, so only one package can be answered
        log.warning("%d packages in the input, predicting %s", len(groups), name)
    try:
        pred = predict_packages(MODEL, {name: groups[name]})[name]
        values = output_values(MODEL, pred)  # raises on non-finite or negative counts
        how = "model"
    except Exception:
        log.exception("full prediction failed for %s, using the history rule", name)
        pred = history_rule(MODEL, groups[name])
        values = output_values(MODEL, pred)
        how = "history rule"
    if not all(math.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError(f"unusable prediction for {name}: {values}")
    log.info("%s (%d records, %s): counts %s -> upload %s", name, len(groups[name]), how,
             " ".join(f"{sev}={pred[sev]:.4f}" for sev in SEVERITIES),
             " ".join(f"{sev}={values[sev]:.4f}" for sev in ALL_SEVERITIES))
    return {f"target_ghsa_{sev}_count_90d": values[sev] for sev in ALL_SEVERITIES}


def to_csv(values: dict[str, float] | None) -> str:
    """One header line and one record; None (prediction failed) gives the model's default."""
    if values is None:
        default = output_values(MODEL, None)
        values = {f"target_ghsa_{sev}_count_90d": default[sev] for sev in ALL_SEVERITIES}
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(TARGETS)
    writer.writerow([f"{values[t]:.4f}" for t in TARGETS])
    return out.getvalue()


def save_records(content: bytes) -> None:
    """Keep the test records of a round. Runs after the upload and never raises."""
    try:
        ROUNDS_DIR.mkdir(parents=True, exist_ok=True)
        path = ROUNDS_DIR / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%f}.csv"
        path.write_bytes(content)
        log.info("records saved to %s", path)
    except Exception:
        log.exception("could not save the records")


def run_round(download_url: str, upload_url: str) -> None:
    values: dict[str, float] | None = None
    content = None
    try:
        response = requests.get(download_url, timeout=TIMEOUT)
        response.raise_for_status()
        content = response.content
        values = predict_values(content.decode("utf-8-sig"))
    except Exception:
        log.exception("prediction failed, uploading the default (no new advisories)")
    try:
        files = {"predictions": ("prediction.csv", to_csv(values), "text/csv")}
        response = requests.post(upload_url, files=files, timeout=TIMEOUT)
        log.info("upload: HTTP %d %s", response.status_code, response.text[:2000])
    except Exception:
        log.exception("upload failed")
    if content is not None:
        save_records(content)


@app.post("/predict", status_code=200)
def predict(payload: EvaluationBody, background_tasks: BackgroundTasks):
    background_tasks.add_task(run_round, payload.testdata_download_endpoint,
                              payload.prediction_upload_endpoint)
    return {"status": "prediction started"}


@app.get("/health", status_code=200)
def health():
    return {"health": "up"}
