import json

import numpy as np
import pytest

from tools.eval import summarize_paths_v155 as report


def test_simple_and_averaged_changes():
    # Rows are spatial hosts, columns temporal readouts.
    d = report.contrasts(np.array([10., 13., 15., 20.]))
    assert d['host_at_open'] == 5 and d['host_at_winner'] == 7
    assert d['head_at_open'] == 3 and d['head_at_winner'] == 5
    assert d['host'] == 6 and d['head'] == 4 and d['interaction'] == 2
    assert d['host']+d['head'] == d['delta'] == 10


def test_no_empty_union_imputation_and_binary_vs_semantics():
    cm = np.zeros((18, 18), np.int64)
    cm[4, 4], cm[4, 7], cm[4, 17], cm[17, 4], cm[17, 17] = 2, 3, 3, 2, 8
    s = report.metrics(cm)
    assert s['car'] == 20 and s['pedestrian'] == 0
    assert s['miou17'] == pytest.approx(20/17)
    assert s['geometry'] == 50
    assert s['nonfree_recall'] == 62.5 and s['free_false_positive'] == 20


def test_horizons_pool_only_after_scoring():
    data = np.array([[60., 10., 20., 30., 40.], [75., 1., 2., 3., 4.]])
    result = dict(report.endpoints(data))
    np.testing.assert_array_equal(result['current'], [60., 75.])
    np.testing.assert_array_equal(result['future'], [25., 2.5])
    np.testing.assert_array_equal(result['2.0'], [40., 4.])


def test_missing_records_contribute_no_support():
    values = np.array([1., 3., 1., 2., 100./3.])
    records = {(0, 'oo', 'scene-0103', 4, 4, 'entered'): values}
    assert len(report.scopes()) == 9
    np.testing.assert_array_equal(report.pool(records, 0, 'oo', (0, 1), 4, 4, 'entered'), values)
    assert not report.pool(records, 0, 'oo', (1,), 4, 4, 'entered').any()


def test_motion_denominator_validation():
    key = (0, 'oo', 'scene-0103', 4, 4, 'entered')
    with pytest.raises(ValueError):
        report.add_motion({}, key, np.array([1., 5., 2., 1., 0.]))
    records = {}
    row = np.array([1., 5., 1., 2., 20.])
    report.add_motion(records, key, row)
    with pytest.raises(ValueError):
        report.add_motion(records, key, row)


def test_manifest_and_shard_identity(tmp_path):
    sample = tmp_path/'test_000.pt'
    sample.write_bytes(b'abc')
    item = dict(phase='test', name=sample.name, n=162, start=0, bytes=3, sha256=report.digest(sample))
    manifest = tmp_path/'v131_inputs.json'
    manifest.write_text(json.dumps(dict(shards=[item])))
    expected = report.digest(manifest)
    assert report.verify_inputs(tmp_path, tmp_path, expected)['windows'] == 162
    sample.write_bytes(b'xyz')
    with pytest.raises(ValueError):
        report.verify_inputs(tmp_path, tmp_path, expected)
