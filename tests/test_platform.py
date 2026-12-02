import tempfile, os, shutil
from pathlib import Path
import pytest

state = tempfile.TemporaryDirectory()
os.environ["EEG_STATE"] = state.name
from fastapi.testclient import TestClient
from apps.api.main import app
from apps.worker.main import once
from packages.models import load, torch
from packages.eeg import *
from packages.store import ROOT, sql

torch.set_num_threads(2)
api = TestClient(app)
SAMPLE = ROOT / "samples/S011R04.edf"


@pytest.fixture(scope="module")
def rec():
    with SAMPLE.open("rb") as f:
        r = api.post("/api/recordings", files={"file": (SAMPLE.name, f)})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize(
    "name,data",
    [
        ("bad.edf", b"garbage"),
        ("bad.txt", b"x"),
        ("missing.edf", b"0       " + b" " * 248),
    ],
)
def test_invalid(name, data):
    assert api.post("/api/recordings", files={"file": (name, data)}).status_code == 422


def test_annotation_context():
    with read(SAMPLE) as raw:
        for run in (None, 1, 3, 5):
            assert events(raw, run) == []
        for r in (4, 8, 12, 6, 10, 14):
            assert {e["label"] for e in events(raw, r)} == set(RUNS[r])
    assert context("unknown.edf") == (None, None)


def test_preview_and_epochs(rec):
    uid = rec["id"]
    p = api.post(
        f"/api/recordings/{uid}/preview?start=4&seconds=2",
        json={"channels": ["C3", "C4"]},
    ).json()
    assert np.shape(p["raw"]) == (2, 320) and p["raw"] != p["filtered"]
    assert api.post(f"/api/recordings/{uid}/preprocess", json={}).json()["accepted"] > 0
    assert (
        api.post(
            f"/api/recordings/{uid}/preview", json={"low": 40, "high": 10}
        ).status_code
        == 422
    )
    assert (
        api.post(
            f"/api/recordings/{uid}/preview", json={"channels": ["unknown"]}
        ).status_code
        == 422
    )


@pytest.mark.parametrize(
    "folder", sorted(p.parent for p in (ROOT / "models").glob("*/report.json"))
)
def test_worker_pipeline(rec, folder):
    sample = SAMPLE
    if folder.name.endswith("v2.0"):
        sample = ROOT / "tests/fixtures/S041R04.edf"
        with sample.open("rb") as f:
            rec = api.post("/api/recordings", files={"file": (sample.name, f)}).json()
    r = api.post("/api/jobs", json={"recording": rec["id"], "model": folder.name})
    assert r.status_code == 200
    uid = r.json()["id"]
    url = "/api/jobs/" + uid
    assert api.get(url).json()["status"] == "queued"
    assert once()
    j = api.get(url).json()
    assert j["status"] == "succeeded", j["error"]
    assert j["result"] and j["completed"] >= j["started"]
    import csv

    expected = [
        r
        for r in csv.DictReader((folder / "predictions.csv").open())
        if r["recording"] == sample.name
    ]
    assert [CLASSES[int(row["prediction"])] for row in expected] == [
        r["prediction"] for r in j["result"]
    ]
    assert api.get("/api/reports/" + folder.name + "/report.json").status_code == 200


def test_unknown_context():
    with SAMPLE.open("rb") as f:
        r = api.post("/api/recordings", files={"file": ("unknown.edf", f)})
    result = r.json()
    assert not result["trials"]
    assert (
        api.post(
            "/api/jobs", json={"recording": result["id"], "model": "CNN-4-v1.0"}
        ).status_code
        == 422
    )


def test_failed_retry(rec):
    uid = api.post(
        "/api/jobs", json={"recording": rec["id"], "model": "CNN-4-v1.0"}
    ).json()["id"]
    src = Path(state.name) / (rec["id"] + ".edf")
    tmp = src.with_suffix(".tmp")
    src.rename(tmp)
    try:
        once()
    finally:
        tmp.rename(src)
    assert api.get("/api/jobs/" + uid).json()["status"] == "failed"
    new = api.post("/api/jobs/" + uid + "/retry").json()["id"]
    assert uid != new and once()
    assert api.get("/api/jobs/" + new).json()["status"] == "succeeded"


def test_integrity(tmp_path):
    folder = ROOT / "models/CNN-4-v1.0"
    shutil.copytree(folder, tmp_path / "bundle")
    (tmp_path / "bundle/weights.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        load(tmp_path / "bundle")


def test_split_integrity():
    models = api.get("/api/models").json()
    for version, k in [(v, k) for v in ("1.0", "2.0") for k in (2, 4)]:
        subset = [
            m for m in models if len(m["classes"]) == k and m["version"] == version
        ]
        assert len(subset) == 4 and len({m["heldout_sha256"] for m in subset}) == 1
        s = subset[0]["config"]
        assert not (set(s["test"]) & set(s["train"] + s["validation"]))
        assert not (set(s["train"]) & set(s["validation"]))
