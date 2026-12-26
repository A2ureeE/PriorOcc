import numpy as np
import pytest

from tools.eval import report_pedestrian_history as ph


def example():
    data = {}
    for run in ('a','b'):
        for s in (0,1):
            for method in ph.METHODS:
                for k in range(5):
                    m = np.zeros((18,18),dtype=np.int64)
                    m[7,7] = 10+(run=='b')+(method=='fixed_flux')*(run=='b')+s+k
                    m[7,17] = 18-m[7,7]
                    m[17,7],m[17,17] = 2,98
                    data[run,method,s,k] = m
    return data


def test_paired_misses_and_history_interaction():
    rows = list(ph.summarize(example(),'a','b'))
    r, = [r for r in rows if r['method']=='fixed_flux' and r['step']=='future' and r['seed']=='mean']
    assert r['ped_delta']==pytest.approx(10.)
    assert r['miou17_delta']==pytest.approx(10./17)
    assert r['ped_fewer_misses']==pytest.approx(10.)
    assert r['ped_teacher_history']==pytest.approx(5.)
    assert r['ped_history']==pytest.approx(5.)
    assert r['ped_fp_other_change']==0 and r['ped_tp_change']==2


def test_incomplete_sequence_is_rejected():
    m = example()
    del m['a','current',1,2]
    with pytest.raises(ValueError):
        list(ph.summarize(m,'a','b'))
