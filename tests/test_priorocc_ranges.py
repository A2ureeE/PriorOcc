import csv
import json
import pytest
from tools.eval import report_prior_ranges as rr
from tools.eval.check_window_restart import cache_digest


def test_resume_inputs_track_external_contents(tmp_path):
    path = tmp_path/'v98_inputs.json'
    path.write_text(json.dumps(dict(cache='base',layout='centres')))
    (tmp_path/'base').write_bytes(b'input')
    (tmp_path/'centres').write_bytes(b'm1')
    first = cache_digest(path)
    (tmp_path/'centres').write_bytes(b'm2')
    second = cache_digest(path)
    assert first['layout'] != second['layout']
    assert first['cache'] == second['cache'] and first['manifest'] == second['manifest']


def test_equal_weight_future_and_fail_closed_on_region_drift(tmp_path):
    path = tmp_path/'sample.csv'
    rows = []
    for probe in ('clean','reverse_xy'):
        for step in range(5):
            for r in rr.REGIONS:
                rows.append(dict(variant='candidate',seed=0,step=step,probe=probe,region=r,
                                 anchors=138 if step else 162,sha256='b'*64,
                                 **{x:(step if probe=='clean' else 1.) for x in rr.METRICS},
                                 **{f'gt_{i}':3 if r=='all' else 1 for i in range(18)}))
    def write():
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    write()
    out = list(rr.summarize(*rr.read([path],seeds=[0]),'candidate',seeds=[0]))
    assert out[-1]['miou17_vs_clean'] == -1.5 and out[-1]['task']=='future'
    rows[-1]['gt_7'] = 2
    write()
    with pytest.raises(ValueError,match='label counts'):
        rr.read([path],seeds=[0])
