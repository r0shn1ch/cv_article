"""Reproduce the local error and the one-pixel shift control in Fig. 1.

VORD 036, frame 16 (one-based). Pixel coordinates below are zero-based.
The stored mask is the original removal mask, before any dilation.
The reference crop includes one extra column on the left. The two
predictions use the exact 47 x 26 window shown in the paper.
"""

import csv
from pathlib import Path

import numpy as np


def mae(a, b):
    """Mean absolute error in RGB with channel values scaled to [0, 1]."""
    return np.abs(a.astype(np.float64) - b.astype(np.float64)).mean() / 255


def main():
    directory = Path(__file__).resolve().parent / "measurements"
    with np.load(directory / "vord036_detail.npz", allow_pickle=False) as data:
        mask = data["mask"]
        reference = data["reference"]
        base = data["casper"]
        result = data["full"]
    assert mask.shape == (144, 256) and mask.dtype == np.bool_
    assert reference.shape == (26, 48, 3)
    assert base.shape == result.shape == (26, 47, 3)
    assert all(v.dtype == np.uint8 for v in (reference, base, result))
    with (directory / "vord036_frames.csv").open(encoding="utf-8") as handle:
        frame = next(row for row in csv.DictReader(handle) if int(row["frame"]) == 16)
    assert mask.sum() == int(frame["pixels"]) == 7826
    region = np.zeros_like(mask)
    region[53:79, 119:166] = True
    assert mask[region].all() and region.sum() == 1222

    # Shift the reference one pixel to the right only inside the fixed window.
    # All other pixels keep their reference values, so their residual is zero.
    target = reference[:, 1:]
    shifted = reference[:, :-1]
    error = np.zeros((*mask.shape, 3), dtype=np.float64)
    error[region] = np.abs(shifted.astype(np.int16) - target).reshape(-1, 3) / 255
    local = error[region].mean()
    total = error[mask].mean()
    share = region.sum() / mask.sum()
    np.testing.assert_allclose(total, share * local, rtol=1e-12)
    np.testing.assert_allclose([local, total], [0.03936, 0.00615], atol=5e-6, rtol=0)
    assert round(local / total, 1) == 6.4
    gain = 100 * (1 - mae(result, target) / mae(base, target))
    assert round(gain, 1) == 48.5

    print(f"Window: {region.sum()} of {mask.sum()} pixels ({share:.2%})")
    print(f"One-pixel control: window MAE {local:.5f}, mask MAE {total:.5f}")
    print(f"Window-to-mask ratio: {local / total:.2f}")
    print(f"Measured reconstruction: CASPER-Wan {mae(base, target):.5f}, "
          f"full method {mae(result, target):.5f}, reduction {gain:.1f}%")


if __name__ == "__main__":
    main()
