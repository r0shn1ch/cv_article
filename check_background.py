"""Reproduce the L1 bound and the contribution of the final correction on VORD.

With no arguments, check the per-video measurements stored with the paper.
With --raw DIRECTORY, recalculate them from the uncompressed model outputs,
camera-alignment statistics and paired reference frames. No model is loaded.
"""
from pathlib import Path
import argparse
import csv
import numpy as np


def terms(generated, mask, z, q):
    """Unrounded estimate, reference colour b* and mixing coefficient omega."""
    g = generated[mask].astype('f')
    a = z[mask].astype('f')
    b = a[:, :3]
    samples = q[mask].astype('f')
    h = samples[:, :3]
    clip = lambda x: np.clip(x, 0, 1)
    weight = clip((a[:, 3]-1)/5)*np.exp(-a[:, 4]/16)*(.52+.48*np.exp(-a[:, 5]/40))
    beta = (clip(((g-b).mean(-1)+2)/12)*clip((samples[:, 6]-3)/6)
            * np.exp(-np.maximum((h-g).mean(-1)-5, 0)/12))
    ref = b + (h-b)*beta[:, None]
    weight *= np.exp(-np.maximum(0, (g-ref).mean(-1)-8)/15)
    weight *= np.exp(-np.maximum(0, np.abs(g-ref).mean(-1)-28)/28)
    omega = np.minimum(.9, weight)
    return g + omega[:, None]*(ref-g), ref, omega


def measure(i, path):
    with np.load(path / f'real/{i:03}.npz') as raw:
        mask = raw['m'] > 0
        y = raw['gt'][mask].astype('float64')
    with np.load(path / f'temporal/{i:03}.npz') as raw:
        z = raw['v']
    q = np.load(path / f'quantiles/{i:03}.npy')
    generated = np.load(path / f'pred/hint_lora/{i:03}.npy')
    estimate, ref, omega = terms(generated, mask, z, q)
    g = generated[mask].astype('float64')
    before = np.abs(g-y).mean(1)/255
    anchor = np.abs(ref-y).mean(1)/255
    exact = g + omega[:, None].astype('float64') * (ref.astype('float64')-g)
    unrounded = np.abs(exact-y).mean(1)/255
    final = np.rint(estimate).clip(0, 255)
    after = np.abs(final-y).mean(1)/255
    lower = omega * (before-anchor)
    # Triangle inequality, before rounding. Check every nonempty masked pixel.
    assert np.all(before-unrounded >= lower-1e-12)
    assert np.all(before-after >= lower-1/510-1e-7)
    return dict(case=i, pixels=len(y), before=before.mean(), after=after.mean(),
                unrounded=unrounded.mean(), lower=lower.mean(), weight=omega.mean())


def read(f):
    with f.open(encoding='utf-8-sig', newline='') as h:
        return list(csv.DictReader(h))


def check(rows, scores):
    assert [int(r['case']) for r in rows] == list(range(50))
    arr = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    for col, method in [('before', 'hint_lora'), ('after', 'full')]:
        group = sorted([s for s in scores if s['method'] == method], key=lambda s: int(s['case']))
        assert [int(g['case']) for g in group] == list(range(50))
        np.testing.assert_array_equal(arr['pixels'], [int(g['mask_pixels']) for g in group])
        np.testing.assert_allclose(arr[col], [float(g['mask']) for g in group], rtol=0, atol=1e-6)
    lower = arr['lower']
    improvement = arr['before']-arr['after']
    assert np.all(arr['before']-arr['unrounded'] >= lower-1e-12)
    assert np.all(improvement >= lower-1/510-1e-7)
    enough = lower > 1/510+1e-7
    assert np.all(improvement[enough] > 0)
    print('Videos with positive bound after rounding:', enough.sum())
    print('Videos with measured improvement:', (improvement > 0).sum())
    print('Mean lower bound before rounding:', lower.mean())
    print('Mean lower bound after rounding:', lower.mean()-1/510)
    print('Mean measured gain:', improvement.mean())
    print('Relative bound (%):', 100*(lower.mean()-1/510)/arr['before'].mean())
    print('Relative gain (%):', 100*improvement.mean()/arr['before'].mean())
    print('Masked pixels across all videos:', int(arr['pixels'].sum()))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--raw', type=Path)
    arg.add_argument('--write', type=Path)
    arg.add_argument('--measurements', type=Path, default=root / 'measurements')
    options = arg.parse_args()
    if options.raw:
        rows = [measure(i, options.raw) for i in range(50)]
    else:
        rows = read(options.measurements / 'correction.csv')
    check(rows, read(options.measurements / 'scores.csv'))
    if options.write:
        with options.write.open('w', encoding='utf-8', newline='') as handle:
            out = csv.DictWriter(handle, list(rows[0]), lineterminator='\n')
            out.writeheader()
            out.writerows(rows)
