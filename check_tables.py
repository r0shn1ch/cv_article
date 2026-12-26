"""Reproduce the tables from archived measurements. CPU only, NumPy required."""
from pathlib import Path
import csv
import json
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent / "measurements"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def vector(rows, key):
    return np.array([float(row[key]) for row in rows], dtype=np.float64)


def grouped(rows, key):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def compare(x, y, seed=45102):
    """Resample complete paired clips. Positive value means lower error for x."""
    assert x.shape == y.shape and x.ndim == 1
    n = len(x)
    idx = np.random.default_rng(seed).integers(0, n, (20000, n))
    gain = 100 * (1 - x.mean() / y.mean())
    draws = 100 * (1 - x[idx].sum(1) / y[idx].sum(1))
    low, high = np.percentile(draws, (2.5, 97.5))
    return np.array([gain, low, high, (x < y).sum()])


def training():
    for name in ("syn", "hinted", "control", "feedback"):
        runs = read("training/" + name)
        plan = json.loads((ROOT / "training" / (name + ".json")).read_text(encoding="utf-8-sig"))
        assert len(runs) == len(plan) == (4320 if name == "syn" else 350)
        assert np.isfinite(vector(runs, "loss")).all()
        assert np.array_equal(vector(runs, "n"), np.arange(1, len(plan) + 1))
        if name == "syn":
            assert [(int(v["scene"]), v["command"]) for v in runs] == [(q[0], q[1]) for q in plan]
            assert {(q[0], q[1]) for q in plan} == {(i, j) for i in range(2160) for j in "AB"}
        else:
            assert [v["case"] for v in runs] == [q[0] for q in plan]
            assert len({q[0] for q in plan}) == 350
    print("Training records verified. Q/V trainable parameters:", 30 * 2 * 2 * 1536 * 8)


def vord():
    data = grouped(read("scores"), "method")
    assert len(data) == 11
    for v in data.values():
        assert [int(q["case"]) for q in v] == list(range(50))
    print("I. VORD. Columns: mask, outside, Sobel, temporal")
    for key, rows in data.items():
        print(key, *(f"{vector(rows, col).mean():.5f}" for col in ("mask", "outside", "mask_edges", "motion")))
    print("II. Gain, paired 95% interval, wins")
    for ref, target in {
        "wide": (28.39, 14.54, 40.92, 46),
        "rose": (61.01, 46.34, 71.38, 49),
        "propainter": (55.37, 37.39, 68.05, 47),
        "hint_lora": (27.38, 19.82, 36.37, 47),
        "hint_corrected": (0.0763, -0.00377, 0.13899, 35),
    }.items():
        value = compare(vector(data["full"], "mask"), vector(data[ref], "mask"))
        np.testing.assert_allclose(value, target, atol=0.00501, rtol=0)
        print(ref, value.round(5))
    edge = compare(vector(data["full"], "mask_edges"), vector(data["wide"], "mask_edges"))
    np.testing.assert_allclose(edge, [40.73, 33.58, 46.75, 48], atol=0.00501, rtol=0)
    print("Sobel", edge.round(5))
    motion = compare(vector(data["full"], "motion"), vector(data["wide"], "motion"))
    print("Temporal", motion.round(5))
    a, b = [vector(data[k], "mask") for k in ("full", "wide")]
    print("Median per-video gain", np.median(100 * (1 - a / b)))
    for i, g in [(36, 45.9), (5, 47.0), (45, 50.3)]:
        assert abs(100 * (1 - a[i] / b[i]) - g) < 0.05
    active = [v for v in read("vord036_frames") if int(v["pixels"]) > 0]
    assert len(active) == 29 and np.all(vector(active, "full") < vector(active, "casper"))
    for name, mode in [("full", a), ("casper", b)]:
        weighted = np.average(vector(active, name), weights=vector(active, "pixels"))
        np.testing.assert_allclose(weighted, mode[36], atol=1e-6)


def controlled():
    pairs = grouped(read("pairs"), "scene")
    assert len(pairs) == 36
    for k in pairs:
        pairs[k] = sorted(pairs[k], key=lambda v: v["level"])
        assert [v["level"] for v in pairs[k]] == ["fast", "slow"]
    print("III. Fast, slow, count with higher error, paired interval of difference")
    for k in ("hidden", "center", "boundary"):
        a, b = np.array([[float(q[k]) for q in v] for v in pairs.values()]).T
        delta = np.random.default_rng(907).choice(b - a, (20000, 36)).mean(1)
        if k == "hidden":
            assert (b > a).sum() == 32
            assert np.isclose(100 * (b.mean() / a.mean() - 1), 8.76, atol=0.005)
        print(k, a.mean(), b.mean(), (b > a).sum(), np.percentile(delta, (2.5, 97.5)))
    rows = read("screen")
    assert len(rows) == 104
    print("IV. Frames, mean hidden-area errors by level")
    for duration in (2, 6, 12, 20, 28, 33):
        groups = grouped([v for v in rows if int(v["duration"]) == duration], "level")
        assert all(len(q) == 4 for q in groups.values())
        print(duration, *(f"{vector(groups[k], 'hidden').mean():.4f}" for k in sorted(groups)))
    short, full = [vector([v for v in rows if int(v["duration"]) == j and v["level"] == "4"], "hidden").mean() for j in (28, 33)]
    assert np.isclose(100 * (1 - short / full), 80.6, atol=0.05)
    print("V. Real footage with CGI occluder")
    rows = read("hybrid")
    assert len(rows) == 22 and (vector(rows, "hidden") > vector(rows, "mask")).all()
    print(*(vector(rows, k).mean() for k in ("mask", "hidden", "visibleB")))
    active = [v for v in read("segmentation") if v["active"] == "1"]
    clips = grouped(active, "id")
    assert len(clips) == 21 and len(active) == 266
    for key in ("ref_iou", "pred_iou", "ref_biou", "pred_biou"):
        print(key, np.mean([vector(v, key).mean() for v in clips.values()]))
    print("VI. Controlled defects")
    rows = read("defects")
    assert len(rows) == 266 and len(grouped(rows, "scene")) == 209
    for a, b in [("bias", "flicker"), ("blur2", "blur5"), ("erode1", "erode3")]:
        x, y = vector(rows, a), vector(rows, b)
        assert (y > x).all()
        print(a, b, x.mean(), y.mean())
    print("VII. Agreement with the SSIM ranking")
    for split, expected in [("validation", (68, 100, 101)), ("holdout", (80, 102, 103))]:
        rows = read(split)
        v = tuple(int(vector(rows, k).sum()) for k in ("L9_rgb", "fg0_cap0.25", "fg0_cap0.0"))
        assert len(rows) == 110 and v == expected
        print(split, v)


if __name__ == "__main__":
    training()
    vord()
    controlled()
    print("All checks passed.")
