import hashlib
import platform
import psutil
from fastapi import FastAPI, UploadFile, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import json, time, uuid
from pathlib import Path
from packages.eeg import CHANNELS, DEFAULT, epochs, metadata, read, signals
from packages.store import HOME, ROOT, bundles, enqueue, jobs, listings, sql

app = FastAPI(title="Neurofield | EEG research API")


@app.exception_handler(ValueError)
async def invalid(_, exc):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


def record(uid):
    rows = sql("SELECT meta FROM recordings WHERE id=:id", id=uid)
    if not rows:
        raise HTTPException(404, "Recording unavailable")
    return json.loads(rows[0]["meta"])


def save(src, name):
    if not name.lower().endswith(".edf"):
        raise ValueError("Select an EDF or EDF+ recording.")
    uid = uuid.uuid4().hex
    path = HOME / (uid + ".edf")
    try:
        with path.open("xb") as out:
            while block := src.read(1024 * 1024):
                if out.tell() + len(block) > 32 * 1024**2:
                    raise ValueError("32 MB upload limit")
                out.write(block)
        # Bound decoded data independently of the compressed/header representation.
        with path.open("rb") as f:
            h = f.read(256)
            if len(h) != 256 or h[:8].strip() != b"0":
                raise ValueError("Invalid EDF header")
            channels = int(h[252:256])
            records = int(h[236:244])
            if not 1 <= channels <= 256 or records < 1:
                raise ValueError("Unsupported EDF dimensions")
            sh = f.read(256 * channels)
            rates = [
                int(sh[216 * channels + 8 * i : 216 * channels + 8 * (i + 1)])
                for i in range(channels)
            ]
            if min(rates) < 1 or records * max(rates) * channels > 20_000_000:
                raise ValueError("Recording exceeds decoded size limit")
            if int(h[184:192]) + 2 * records * sum(rates) != path.stat().st_size:
                raise ValueError("Unexpected EDF file length")
        with read(path) as raw:
            if raw.n_times / raw.info["sfreq"] > 3600:
                raise ValueError("One-hour recording limit")
            meta = metadata(raw, name)
        sql(
            "INSERT INTO recordings VALUES(:id,:t,:m)",
            id=uid,
            t=time.time(),
            m=json.dumps(meta),
        )
        return dict(id=uid, **meta)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise ValueError(str(exc)) from exc


@app.post("/api/recordings")
def upload(file: UploadFile):
    return save(file.file, Path(file.filename or "upload").name)


@app.post("/api/sample")
def sample():
    with (ROOT / "samples/S011R04.edf").open("rb") as f:
        return save(f, "S011R04.edf")


@app.get("/api/recordings")
def recordings():
    return listings()


@app.get("/api/recordings/{uid}")
def detail(uid: str):
    return record(uid)


class Config(BaseModel):
    channels: list[str] = Field(default=CHANNELS, min_length=1, max_length=64)
    low: float = Field(8, gt=0, lt=79)
    high: float = Field(30, gt=0, lt=80)
    reject_uv: float = Field(350, ge=0, le=10000)
    seconds: float = Field(3, ge=0.25, le=4)
    offset: float = Field(0.5, ge=0, le=2)

    def config(self):
        if self.low >= self.high or len(set(self.channels)) != len(self.channels):
            raise ValueError("Check passband and unique channel selection.")
        return dict(DEFAULT, **self.model_dump())


@app.post("/api/recordings/{uid}/preview")
def preview(
    uid: str,
    c: Config,
    start: float = Query(0, ge=0),
    seconds: float = Query(3, ge=0.25, le=10),
):
    meta = record(uid)
    cfg = c.config()
    i = round(start * 160)
    with read(HOME / (uid + ".edf")) as raw:
        a, b = signals(raw, cfg)
    if i >= a.shape[1]:
        raise ValueError("Window starts after recording ends.")
    sl = slice(i, i + round(seconds * 160))
    return dict(
        rate=160,
        start=start,
        raw=a[:, sl].round(3).tolist(),
        filtered=b[:, sl].round(3).tolist(),
        channels=c.channels,
    )


@app.post("/api/recordings/{uid}/preprocess")
def preprocess(uid: str, c: Config):
    meta = record(uid)
    cfg = c.config()
    with read(HOME / (uid + ".edf")) as raw:
        x, y, t = epochs(raw, meta["run"], cfg)
    revision = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]
    result = dict(
        config=cfg,
        revision=revision,
        accepted=len(t),
        rejected=len(meta["trials"]) - len(t),
        starts=t,
    )
    sql(
        "INSERT INTO preparations(recording,created,result) VALUES(:r,:t,:v)",
        r=uid,
        t=time.time(),
        v=json.dumps(result),
    )
    return result


@app.get("/api/recordings/{uid}/preprocess")
def preparation_history(uid: str):
    record(uid)
    return [
        dict(created=r["created"], **json.loads(r["result"]))
        for r in sql(
            "SELECT * FROM preparations WHERE recording=:id ORDER BY created DESC",
            id=uid,
        )
    ]


@app.get("/api/models")
def models():
    return list(bundles().values())


@app.get("/api/comparison")
def comparison():
    return [
        {k: m[k] for k in ["id", "heldout_sha256", "test", "validation"]}
        for m in bundles().values()
    ]


@app.get("/api/reports/{mid}/{kind}")
def report(mid: str, kind: str):
    if mid not in bundles() or kind not in ("report.json", "predictions.csv"):
        raise HTTPException(404)
    return FileResponse(ROOT / "models" / mid / kind, filename=mid + "-" + kind)


class Request(BaseModel):
    recording: str
    model: str


@app.post("/api/jobs")
def submit(req: Request):
    meta = record(req.recording)
    m = bundles().get(req.model)
    if not m:
        raise ValueError("Trained bundle unavailable")
    if not meta["trials"] or max(t["label"] for t in meta["trials"]) >= len(
        m["classes"]
    ):
        raise ValueError("Recording run is incompatible with this model.")
    return {"id": enqueue(req.recording, req.model)}


@app.get("/api/jobs")
def history():
    return jobs()


@app.get("/api/jobs/{uid}")
def job(uid: str):
    for j in jobs():
        if j["id"] == uid:
            return j
    raise HTTPException(404)


@app.post("/api/jobs/{uid}/retry")
def retry(uid: str):
    j = job(uid)
    if j["status"] != "failed":
        raise ValueError("Only failed jobs can be retried.")
    return submit(Request(recording=j["recording"], model=j["model"]))


@app.get("/api/system")
def health():
    h = sql("SELECT heartbeat FROM health WHERE id=1")
    return dict(
        backend="online",
        worker="online" if h and time.time() - h[0]["heartbeat"] < 40 else "offline",
        cpu=psutil.cpu_percent(),
        memory=psutil.virtual_memory().percent,
        python=platform.python_version(),
        concurrency=1,
    )


# The shipped production build supports a two-process Windows launch.
from fastapi.staticfiles import StaticFiles

web = ROOT / "apps/web/dist"
if web.is_dir():
    app.mount("/", StaticFiles(directory=web, html=True), name="workspace")
