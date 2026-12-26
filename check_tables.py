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


def selection():
    """Rebuild the prefilled adapter choice before evaluating the held-out clips."""
    rows = read("adapter_validation")
    by_count = grouped(rows, "examples")
    assert len(rows) == 68 and set(by_count) == {"176", "350"}
    expected = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
    scores = {}
    for count, values in by_count.items():
        assert len(values) == len({row["clip"] for row in values}) == 34
        ratios = []
        for metric in ("inside", "outside", "motion"):
            before = vector(values, "base_" + metric)
            after = vector(values, "adapted_" + metric)
            assert np.isfinite(before).all() and np.isfinite(after).all()
            assert np.min(before) >= 0 and np.min(after) >= 0 and before.mean() > 0
            ratios.append(after.mean() / before.mean())
        scores[count] = float(np.dot(ratios, [0.65, 0.15, 0.20]))
        np.testing.assert_allclose(scores[count], expected["prepared"][count], rtol=1e-12)
    assert [r["clip"] for r in by_count["176"]] == [r["clip"] for r in by_count["350"]]
    chosen = int(min(scores, key=scores.get))
    assert chosen == expected["selection"][1] == 176
    print("PROVE-M, prefilled inputs, selected after", chosen, "examples")


def figure_masks():
    """Verify whole-mask and two-pixel boundary IoU against Table V's source rows."""
    def boundary(mask):
        # A 5-by-5 square erosion with neutral (foreground) padding.
        padded = np.pad(mask, 2, constant_values=True)
        interior = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
        return mask & ~interior.all(axis=(-2, -1))

    def overlap(a, b):
        return (a & b).sum() / max(1, (a | b).sum())

    rows = {(row["id"], int(row["frame"])): row for row in read("segmentation")}
    # Figure 8 uses frame 17 in one-based notation. CSV frame indices start at zero.
    with np.load(ROOT / "fig8_masks.npz", allow_pickle=False) as data:
        for clip in ("h001", "h017"):
            target = data[clip + "_annotation"]
            row = rows[clip, 16]
            assert target.dtype == np.bool_ and target.shape == (144, 256)
            assert row["active"] == "1"
            for name, prefix in [("reference", "ref"), ("output", "pred")]:
                mask = data[clip + "_" + name]
                assert mask.dtype == np.bool_ and mask.shape == target.shape
                measured = [overlap(mask, target), overlap(boundary(mask), boundary(target))]
                published = [float(row[prefix + key]) for key in ("_iou", "_biou")]
                np.testing.assert_allclose(measured, published, atol=1e-12, rtol=0)
    print("Figure 8, both clips and both mask metrics verified")


def vord():
    data = grouped(read("scores"), "method")
    assert len(data) == 11
    for v in data.values():
        assert [int(q["case"]) for q in v] == list(range(50))
    print("I. VORD. Columns: mask, outside, Sobel, temporal")
    for key, rows in data.items():
        print(key, *(f"{vector(rows, col).mean():.5f}" for col in ("mask", "outside", "mask_edges", "motion")))
    for method, baseline, metric, expected in (
        ("lora", "synthetic", "mask", 7.02),
        ("full", "temporal", "mask_edges", 7.75),
        ("full", "temporal", "motion", 5.51),
    ):
        delta = compare(vector(data[method], metric), vector(data[baseline], metric))
        assert round(float(delta[0]), 2) == expected
        print(method, "vs", baseline, metric, delta.round(5))
    for metric, best in (("mask", "temporal"), ("mask_edges", "full")):
        assert min(data, key=lambda key: vector(data[key], metric).mean()) == best
    print("II. Gain, paired 95% interval, wins")
    for ref, target in {
        "wide": (28.39, 14.54, 40.92, 46),
        "rose": (61.01, 46.34, 71.38, 49),
        "propainter": (55.37, 37.39, 68.05, 47),
        "hint_lora": (27.38, 19.82, 36.37, 47),
        "hint_corrected": (0.076, -0.004, 0.139, 35),
    }.items():
        value = compare(vector(data["full"], "mask"), vector(data[ref], "mask"))
        digits = 3 if ref == "hint_corrected" else 2
        np.testing.assert_array_equal(value.round(digits), target)
        print(ref, value.round(5))
    print("II. Edge error, paired 95% interval, wins")
    for ref, target in {
        "wide": (40.73, 33.58, 46.75, 48),
        "rose": (62.66, 56.36, 67.95, 48),
        "propainter": (46.24, 37.17, 53.33, 46),
        "hint_lora": (34.05, 27.85, 39.71, 47),
        "hint_corrected": (0.099, 0.035, 0.171, 33),
    }.items():
        value = compare(vector(data["full"], "mask_edges"), vector(data[ref], "mask_edges"))
        digits = 3 if ref == "hint_corrected" else 2
        np.testing.assert_array_equal(value.round(digits), target)
        print(ref, value.round(5))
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


def image_errors(output, target, mask):
    """Table I, in column order. Arrays use frame, row, column, RGB channel."""
    import cv2

    assert output.shape == target.shape == (*mask.shape, 3)
    assert output.dtype == target.dtype == np.uint8 and mask.dtype == np.bool_

    def gradients(video):
        # Keep the frame axis first and the two Sobel components last.
        gray = (cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in video)
        return np.stack([
            np.stack([cv2.Sobel(frame, cv2.CV_32F, dx, 1 - dx, scale=1 / 1020)
                      for dx in (0, 1)], axis=-1)
            for frame in gray
        ])

    residual = (output.astype(np.float32) - target) / 255
    adjacent = mask[:-1] | mask[1:]
    return np.array([
        np.abs(residual[mask]).mean(),
        np.abs(residual[~mask]).mean(),
        np.abs(gradients(output) - gradients(target))[mask].mean(),
        np.abs(np.diff(residual, axis=0)[adjacent]).mean(),
    ], dtype=np.float64)


def raw_scores(directory):
    """Optional check against saved uncompressed model outputs and reference clips."""
    from method.temporal import correct, get_aux

    methods = grouped(read("scores"), "method")
    corrected = {"full": "hint_lora", "hint_corrected": "hint",
                 "base_temporal": "wide", "temporal": "lora"}
    columns = ["mask", "outside", "mask_edges", "motion"]
    largest = 0.0
    count = 0
    for case in range(50):
        with np.load(directory / f"real/{case:03d}.npz", allow_pickle=False) as arrays:
            target = arrays["gt"]
            mask = arrays["m"] > 0
        observations = get_aux(case, directory)
        for method, records in methods.items():
            source = corrected.get(method, method)
            output = np.load(directory / f"pred/{source}/{case:03d}.npy", allow_pickle=False)
            if method in corrected:
                output = correct(output, mask, *observations)
            row = records[case]
            assert int(row["case"]) == case and int(row["mask_pixels"]) == mask.sum()
            reference = np.array([float(row[k]) for k in columns])
            actual = image_errors(output, target, mask)
            np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-7,
                                       err_msg=f"Clip {case}, method {method}")
            largest = max(largest, float(np.max(np.abs(actual - reference))))
            count += len(columns)
        if (case + 1) % 10 == 0:
            print(f"Checked {case + 1} of 50 clips")
    assert count == 2200
    print(f"Checked {count} measurements, maximum absolute difference {largest:.3g}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="directory with real, pred, temporal and quantiles")
    args = parser.parse_args()
    training()
    selection()
    figure_masks()
    vord()
    controlled()
    if args.raw is not None:
        raw_scores(args.raw)
    print("All checks passed.")
