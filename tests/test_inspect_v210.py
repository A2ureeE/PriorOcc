from collections import defaultdict

import numpy as np
import pytest

from tools.eval import inspect_v210 as study
from tools.eval import audit_report_v210 as report


def case():
    positions = np.asarray([0,1,3,17,18,32,48,64,65])
    truth = np.array([11,4,4,4,4,7,17,12,17])
    regions = [('car',4,'moving',np.array([3,4]),np.array([8])),
               ('parked',4,'parked',np.array([1,2]),np.array([],dtype=int))]
    event = ((2,'scene',1,1,'car','source','departed',1),(np.array([64]),np.array([65])))
    masks,tracks,sites = study.strata(truth,positions,regions,[event])
    before = np.array([4,11,4,11,4,7,17,4,4])
    pred = np.repeat(before[None,:],len(study.ARMS),axis=0)
    pred[1] = truth
    pred[2,6] = 4
    return truth,masks,tracks,sites,pred


def test_audited_partitions_and_observed_lower_support():
    truth,masks,tracks,sites,pred = case()
    assert np.all(np.stack([masks[k] for k in report.PARTS]).sum(0)==1)
    assert np.array_equal(np.flatnonzero(masks['car_low_known']),[1])
    assert np.array_equal(np.flatnonzero(masks['car_low_other']),[3])
    assert np.array_equal(np.flatnonzero(masks['car_higher']),[2,4])
    assert np.array_equal(np.flatnonzero(masks['ground_below']),[0])
    assert np.array_equal(np.flatnonzero(masks['entered_low']),[3])
    assert np.array_equal(np.flatnonzero(masks['parked_low']),[1])
    assert np.array_equal(np.flatnonzero(masks['departed_floor']),[7])
    info = list(study.instances(('scene',1,1),truth,pred,tracks,sites))
    assert tuple(info[0][len(study.EVENT):len(study.EVENT)+10])==(1,1,0,0,0,2,0,1,1,1)


def test_transitions_match_dense_counts_and_bad_partition_rejected():
    truth,masks,_,_,pred = case()
    values = study.effects(truth,pred,masks)
    counts = defaultdict(lambda:np.zeros(len(study.COUNTS),dtype=int))
    for layer in report.PARTS:
        report.validate(dict(zip(study.ARMS,values[layer])),counts)
    assert np.array_equal(counts['cover'],[9,9,5,0,4,2,2,2,2,1,0,0,0,5])
    assert counts['geometry'][3]==1 and counts['geometry'][10]==1
    wrong = dict(zip(study.ARMS,values['air']))
    wrong['geometry'][1] += 1
    with pytest.raises(ValueError,match='transition'):
        report.validate(wrong,counts)
