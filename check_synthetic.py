"""Verify the synthetic validation curve, masks and matched-frame experiment."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def inventory():
    rows = read('dataset/manifest.csv')
    assert len(rows) == len({row['input_sha256'] for row in rows}) == 2700
    assert len({row[side] for side in 'AB' for row in rows}) == 30
    assert Counter(row['split'] for row in rows) == dict(train=2160, validation=270, test=270)
    by_setting = defaultdict(list)
    for row in rows:
        by_setting[row['setting']].append(row['split'])
    assert len(by_setting) == 300
    assert all(len(splits) == 9 and len(set(splits)) == 1 for splits in by_setting.values())
    scenes = {row['id']: row for row in rows}
    pairs = {(sid, side) for sid, v in scenes.items() if v['split'] == 'train' for side in 'AB'}
    log = read('measurements/training/syn.csv')
    assert len(log) == len(pairs) == 4320
    assert {(f"s{int(row['scene']):04d}", row['command']) for row in log} == pairs
    print('Scenes, settings, training pairs:', len(scenes), len(by_setting), len(pairs))
    return scenes


def monitor(scenes):
    values = defaultdict(dict)
    for r in read('measurements/syn_validation.csv'):
        sid = r['scene']
        assert scenes[sid]['split'] == 'validation'
        assert float(r['sigma']) == 0.5 and int(r['seed']) == 19000 + int(sid[1:])
        checkpoint = values[int(r['examples'])]
        key = sid, r['command']
        assert key not in checkpoint
        checkpoint[key] = float(r['loss'])
    assert sorted(values) == [0, 216, 864, 1728, 2592, 3456, 4320]
    keys = sorted(values[0])
    assert len(keys) == 24 and len({scenes[s]['setting'] for s, _ in keys}) == 12
    assert {s for s, c in keys if c == 'A'} == {s for s, c in keys if c == 'B'}
    initial = np.array([values[0][key] for key in keys])
    for n, data in sorted(values.items()):
        assert sorted(data) == keys
        v = np.array([data[key] for key in keys])
        assert np.isfinite(v).all() and (v > 0).all()
        gain = 100 * (1 - v.mean() / initial.mean())
        if n == 864:
            assert round(gain, 2) == 18.33
        if n == 4320:
            assert round(gain, 2) == 25.37 and (v < initial).all()
        print(f'{n:4} examples, mean loss {v.mean():.7f}, reduction {gain:.3f}%')


def geometry(scenes):
    source = ROOT / 'dataset' / 'blender'
    specs = json.loads((source / 'scenes.json').read_text(encoding='utf-8-sig'))
    rows = read('measurements/blender_check.csv')
    assert len(rows) == 99 and {r['scene'] for r in rows} == set(specs)
    with np.load(source / 'masks.npz', allow_pickle=False) as masks:
        for sid, spec in specs.items():
            assert scenes[sid]['split'] == 'test'
            assert scenes[sid]['sha256'] == spec['sha256']
            selected = [r for r in rows if r['scene'] == sid]
            assert [int(r['frame']) for r in selected] == list(range(1, 34))
            hidden = masks[sid + '_opened'] == 1
            assert np.all((masks[sid + '_mask'] == 1)[hidden])
            np.testing.assert_array_equal(hidden.sum((1, 2)), [int(r['archive_hidden']) for r in selected])
    for row in rows:
        overlap, union = int(row['intersection']), int(row['union'])
        assert union - overlap == int(row['opened_differences'])
        assert union + overlap == int(row['archive_hidden']) + int(row['blender_hidden'])
    common, total = [sum(int(r[k]) for r in rows) for k in ('intersection', 'union')]
    assert (common, total) == (83377, 83385)
    print('Blender, hidden region: intersection, union, IoU', common, total, common / total)


def occlusion():
    data = {r['id']: r for r in read('measurements/screen.csv')}
    pairs = read('measurements/matched_frame.csv')
    assert len(pairs) == 8
    for row in pairs:
        obs = data[row['id']]
        assert int(row['frame']) == 17 and float(obs['peak']) == 1
        assert abs(float(obs['center']) - float(row['error'])) < 1e-7
    for field, gain in [('hidden', 80.6), ('center', 80.2)]:
        a, b = [np.array([float(data[f'{s}_4_{n}'][field]) for s in ['031', '050', '084', '079']])
                for n in (28, 33)]
        reduction = 100 * (1 - a.mean() / b.mean())
        assert (a < b).all() and round(reduction, 1) == gain
        print(f'{field}: {reduction:.3f}%')


if __name__ == '__main__':
    manifest = inventory()
    monitor(manifest)
    geometry(manifest)
    occlusion()
