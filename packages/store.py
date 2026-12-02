import json, os, time, uuid
from pathlib import Path
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
HOME = Path(os.environ.get("EEG_STATE", ROOT / "var")).resolve()
HOME.mkdir(parents=True, exist_ok=True)
engine = create_engine(
    "sqlite:///" + (HOME / "lab.db").as_posix(), connect_args={"timeout": 15}
)


def sql(query, **params):
    with engine.begin() as conn:
        result = conn.execute(text(query), params)
        return [dict(r) for r in result.mappings()] if result.returns_rows else []


sql(
    "CREATE TABLE IF NOT EXISTS recordings(id TEXT PRIMARY KEY, created REAL, meta TEXT)"
)
sql(
    "CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, recording TEXT, model TEXT, status TEXT, created REAL, started REAL, completed REAL, progress INTEGER, result TEXT, error TEXT)"
)
sql("CREATE TABLE IF NOT EXISTS health(id INTEGER PRIMARY KEY, heartbeat REAL)")


sql("CREATE TABLE IF NOT EXISTS preparations(recording TEXT,created REAL,result TEXT)")


def listings():
    return [
        dict(id=r["id"], created=r["created"], **json.loads(r["meta"]))
        for r in sql("SELECT * FROM recordings ORDER BY created DESC")
    ]


def jobs():
    return [
        dict(r, result=json.loads(r["result"]) if r["result"] else [])
        for r in sql("SELECT * FROM jobs ORDER BY created DESC")
    ]


def bundles():
    return {
        p.parent.name: dict(
            id=p.parent.name,
            benchmark=(
                json.loads((p.parent / "benchmark.json").read_text())
                if (p.parent / "benchmark.json").exists()
                else None
            ),
            **json.loads(p.read_text())
        )
        for p in sorted((ROOT / "models").glob("*/report.json"))
    }


def enqueue(recording, model):
    uid = uuid.uuid4().hex
    sql(
        "INSERT INTO jobs(id,recording,model,status,created,progress) VALUES(:id,:r,:m,'queued',:t,0)",
        id=uid,
        r=recording,
        m=model,
        t=time.time(),
    )
    return uid
