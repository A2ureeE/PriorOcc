"""CPU arithmetic, pooling and archived-protocol checks for geometry attribution."""
import csv
import gzip
import json

import numpy as np
import pytest

from tools.eval import audit_geometry_change as audit
from tools.eval.report_priorocc_joint import metrics


def confusion(fn=0, fp=0):
    cm = np.zeros((18, 18), np.int64)
    cm[4, 4], cm[7, 7], cm[7, 17] = 6, 4 - fn, fn
    cm[17, 11], cm[17, 17] = fp, 30 - fp
    return cm


def test_exact_two_order_decomposition_assigns_misses_by_gt_and_fp_by_prediction():
    a, b = confusion(1, 5), confusion(3, 1)
    # One vehicle is now called a person. Geometry still counts it as a TP.
    b[4, 4] -= 1
    b[4, 7] += 1
    row, cls = audit.split(a, b)
    assert row['base_geo'] == pytest.approx(100 * 9 / 15)
    assert row['candidate_geo'] == pytest.approx(100 * 7 / 11)
    assert row['fn_pp'] == pytest.approx(-100 * (1/15 + 1/11))
    assert row['fp_pp'] == pytest.approx(100 * 8 * (1/11 - 1/15))
    assert row['delta_fn'] == cls['delta_fn'][7] == 2
    assert row['delta_fp'] == cls['delta_fp'][11] == -4
    assert cls['fn_pp'][7] == row['fn_pp'] and cls['fp_pp'][11] == row['fp_pp']
    assert cls['contribution_pp'].sum() == pytest.approx(row['delta_geo_pp'])
    backward, inv = audit.split(b, a)
    assert backward['delta_geo_pp'] == pytest.approx(-row['delta_geo_pp'])
    for key in ('fn_pp', 'fp_pp', 'delta_fn', 'delta_fp', 'contribution_pp'):
        np.testing.assert_allclose(cls[key], -inv[key])


def test_no_occupied_target_and_redistributed_free_false_positives():
    a = np.zeros((18, 18), int)
    a[17, 17] = 9
    b = a.copy()
    b[17, 17], b[17, 3] = 7, 2
    row, _ = audit.split(a, b)
    assert row['delta_geo_pp'] == row['fn_pp'] == row['fp_pp'] == 0.
    assert row['delta_fp'] == 2
    a = confusion(fp=2)
    b = a.copy()
    b[17, 11], b[17, 9] = 0, 2
    row, cls = audit.split(a, b)
    assert row['delta_geo_pp'] == row['delta_fp'] == 0
    assert cls['fp_pp'][11] == -cls['fp_pp'][9] > 0
    for bad in (a[:-1], -a, a.astype(float), a + np.eye(18, dtype=int)):
        with pytest.raises(ValueError):
            audit.split(a, bad)


def test_average_after_step_scoring_never_pools_different_horizons():
    base, candidate = ('base', 'method'), ('new', 'method')
    matrices = {}
    for seed in (2, 3):
        for k in range(5):
            matrices[base, 'all', seed, k] = confusion()
            matrices[candidate, 'all', seed, k] = confusion(fp=30 if k == 4 else 0)
    rows = list(audit.report(matrices, base, candidate, (3, 2), ('all',)))
    assert len(rows) == 18
    row, by_class = rows[-1]
    assert (row['seed'], row['step'], row['seed_step_pairs']) == ('mean', 'mean4d', 8)
    assert row['candidate_geo'] == pytest.approx((300 + 25) / 4)
    assert row['delta_fp'] == 7.5
    assert row['candidate_geo'] != pytest.approx(100 * 10 / 17.5)
    assert sum(v['contribution_pp'] for v in by_class) == pytest.approx(row['delta_geo_pp'])


def archive(root, changed=False, bad_gt=False):
    """Small integer matrices over the real fold's frame indices, no dataset."""
    root.mkdir()
    scenes = [s for s, n in audit.bench.MINI_SIZES.items() for _ in range(n)]
    tr, val = audit.bench.scene_split(scenes, 5)
    anchors = [i for i in val if i-2 in val and i+4 in val and scenes[i-2] == scenes[i] == scenes[i+4]]
    records = []
    with gzip.open(root / 'counts.csv.gz', 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'scene', 'anchor', 'target', 'method', 'step',
                         *(f'gt{i}_pred{j}' for i in range(18) for j in range(18))])
        for seed in (0, 1):
            meta = dict(model='model', train_scenes=sorted({scenes[i] for i in tr}), train_anchors=206,
                        fold=5, seed=seed, sha256=str(seed))
            (root / f'model_{seed}.json').write_text(json.dumps(meta))
            for step in range(5):
                cms = {}
                for i in (anchors if step else val):
                    cm = confusion(fn=seed, fp=10 if changed and scenes[i] == scenes[val[0]] else 0)
                    if bad_gt:
                        cm[17, 17] += 1
                    cms[i] = cm
                    writer.writerow([seed, scenes[i], i, i+step, 'fixed_flux', step, *cm.ravel()])
                for scope in (['all'] if step else ['full_3d', 'all']):
                    ids = val if scope == 'full_3d' else anchors
                    records.append(dict(model='model', seed=seed, method='fixed_flux', scene=scope,
                                        anchors=len(ids), seconds=.5 * step, checkpoint_sha256=str(seed),
                                        **metrics(sum(cms[i] for i in ids))))
    audit.write(root / 'metrics.csv', records)
    return root / 'fixed_flux'


def test_archive_is_pooled_by_scene_and_rechecked_with_shared_gt(tmp_path):
    base = archive(tmp_path / 'baseline')
    candidate = archive(tmp_path / 'candidate', changed=True)
    out = tmp_path / 'out'
    audit.run(base, [candidate], out)
    with (out / 'summary.csv').open() as f:
        rows = {r['scene']: r for r in csv.DictReader(f) if r['seed'] == '0' and r['step'] == '0'}
    assert len(rows) == 5
    assert int(rows['all']['gt_occupied']) == 1620
    fp = sum(int(r['candidate_fp']) for s, r in rows.items() if s != 'all')
    assert int(rows['all']['candidate_fp']) == fp > 0
    assert float(rows['all']['candidate_geo']) == pytest.approx(100 * 1620 / (1620 + fp))
    with pytest.raises(ValueError, match='Inconsistent visible GT'):
        audit.load([base, archive(tmp_path / 'bad', bad_gt=True)], (0, 1))
