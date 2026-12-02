import threading
from filelock import FileLock
import json, time
from packages.store import HOME, ROOT, sql
from packages.eeg import epochs, read
from packages.models import load, scores, torch


def beat():
    sql("INSERT OR REPLACE INTO health VALUES(1,:t)", t=time.time())


def heartbeat(stop):
    while not stop.wait(5):
        beat()


def once():
    rows = sql(
        "UPDATE jobs SET status='running',started=:t,progress=10 WHERE id=(SELECT id FROM jobs WHERE status='queued' ORDER BY created LIMIT 1) RETURNING *",
        t=time.time(),
    )
    if not rows:
        return False
    j = rows[0]
    uid = j["id"]
    try:
        model, m = load(ROOT / "models" / j["model"])
        r = json.loads(
            sql("SELECT meta FROM recordings WHERE id=:r", r=j["recording"])[0]["meta"]
        )
        with read(HOME / (j["recording"] + ".edf")) as raw:
            x, y, starts = epochs(raw, r["run"], m["preprocess"])
        sql("UPDATE jobs SET progress=65 WHERE id=:id", id=uid)
        s = scores(model, m["name"], x)
        result = [
            dict(
                start=t,
                prediction=m["classes"][int(a.argmax())],
                annotation=m["classes"][b],
                scores=a.tolist(),
            )
            for a, b, t in zip(s, y, starts)
        ]
        sql(
            "UPDATE jobs SET status='succeeded',progress=100,completed=:t,result=:r WHERE id=:id",
            id=uid,
            t=time.time(),
            r=json.dumps(result),
        )
    except Exception as exc:
        sql(
            "UPDATE jobs SET status='failed',error=:e,completed=:t WHERE id=:id",
            id=uid,
            e=str(exc),
            t=time.time(),
        )
    return True


def main():
    torch.set_num_threads(2)
    with FileLock(str(HOME / "worker.lock"), timeout=0):
        sql(
            "UPDATE jobs SET status='failed',completed=:t,error='Worker interrupted. Retry this job.' WHERE status='running'",
            t=time.time(),
        )
        stop = threading.Event()
        beat()
        threading.Thread(target=heartbeat, args=(stop,), daemon=True).start()
        try:
            while True:
                if not once():
                    time.sleep(1)
        finally:
            stop.set()
            sql("DELETE FROM health")


if __name__ == "__main__":
    main()
