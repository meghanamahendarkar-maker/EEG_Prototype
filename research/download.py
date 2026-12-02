"""Fetch the public EEGMMIDB EDF+ files into datasets/physionet."""

import hashlib
import json
import argparse
import concurrent.futures
import pathlib
import urllib.request
import time

BASE = "https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0"


def fetch(task):
    subject, run = task
    stem = f"S{subject:03}"
    name = f"{stem}R{run:02}.edf"
    dest = pathlib.Path("datasets/physionet") / stem / name
    expected = json.loads(
        (pathlib.Path(__file__).parent / "recording-sha256.json").read_text()
    ).get(name)
    if dest.exists() and (
        not expected or hashlib.sha256(dest.read_bytes()).hexdigest() == expected
    ):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    mirrors = [
        BASE,
        "https://s3.amazonaws.com/physionet-open/eegmmidb/1.0.0",
        "https://physionet.org/files/eegmmidb/1.0.0",
    ]
    for attempt in range(6):
        try:
            with urllib.request.urlopen(
                f"{mirrors[attempt%3]}/{stem}/{name}", timeout=45
            ) as response:
                data = response.read()
            if data[:8].strip() != b"0" or len(data) < 10000:
                raise ValueError("Invalid EDF response")
            if expected and hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(
                    "Recording does not match the original experiment checksum"
                )
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            print(name, len(data), flush=True)
            return
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 13)))
    ap.add_argument("--runs", type=int, nargs="+", default=[4, 6, 8, 10, 12, 14])
    args = ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [(s, r) for s in args.subjects for r in args.runs]))
