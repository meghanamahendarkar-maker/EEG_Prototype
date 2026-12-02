import json
from pathlib import Path
import numpy as np
import pytest
from packages.models import checksum
from research.optimize import get_cfg
from packages.optimized import views
ROOT = Path(__file__).resolve().parents[1]


def test_new_holdout_and_views():
    cfg = get_cfg()
    assert set(cfg["test"]).isdisjoint(range(1, 13))
    assert len(cfg["train"]) == 30 and len(cfg["validation"]) == len(cfg["test"]) == 8
    x = np.random.default_rng(42).normal(size=(3, 21, 480)).astype("float32")
    original = x.copy()
    base, envelope = views(x)
    shift, _ = views(x, 32)
    assert base.shape == (3, 5, 275) and envelope.shape == (3, 90, 28)
    assert not np.allclose(base, shift)
    assert np.array_equal(x, original)
    assert np.allclose(base[:1], views(x[:1])[0], atol=1e-5)


@pytest.mark.parametrize("folder", sorted((ROOT / "models").glob("*-v2.0")))
def test_validation_lock_and_metrics(folder):
    m = json.loads((folder / "report.json").read_text())
    lock = json.loads((ROOT / "models/v2-selection-lock.json").read_text())
    assert lock[folder.name] == checksum(folder / "locked-selection.json")
    fixed = json.loads((folder / "locked-selection.json").read_text())
    assert "test" not in fixed
    assert fixed["sha256"] == m["sha256"] == checksum(folder / m["file"])
    assert fixed["selected"] == m["selected"]
    for split, n in zip(["training", "validation", "test"], m["split_sizes"]):
        matrix = np.array(m[split]["matrix"])
        assert matrix.sum() == n
        assert m[split]["accuracy"] == pytest.approx(matrix.trace() / n)
    if m["name"] == "MiniRocket":
        chosen = next(
            r
            for r in m["candidates"]
            if r["profile"] == m["selected"]["profile"]
            and r["kernels"] == m["selected"]["kernels"]
            and r["alpha"] == m["selected"]["alpha"]
        )
        assert chosen["validation"] == max(r["validation"] for r in m["candidates"])
    else:
        rows = [r for c in m["candidates"] for r in c["curve"]]
        selected = m["curve"][m["selected"]["epoch"] - 1]
        key = lambda r: (r["validation_balanced_accuracy"], -r["validation"])
        assert key(selected) == max(map(key, rows))
        assert selected["train_accuracy"] == pytest.approx(
            m["training"]["accuracy"], abs=1e-6
        )
