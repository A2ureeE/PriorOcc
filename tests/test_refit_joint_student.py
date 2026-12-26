import csv
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import refit_joint_student as joint


def test_jpeg_provider_exposes_only_requested_split():
    encoder = joint.Images(None,None,{1: ['camera']})
    with pytest.raises(KeyError):
        encoder[2]


def test_instances_weighted_separately_from_voxels(tmp_path):
    def groups(a,t):
        assert a==2 and 2<=t<=6
        if a==t:
            return
        yield 'a',4,'moving','entered',np.array([0,1,2])
        yield 'b',4,'moving','entered',np.array([3])
    counter = joint.Motion(SimpleNamespace(subsets=groups),[2,3,4,5,6],['s']*5,[0])
    pred = np.tile(np.array([4,4,17,7],dtype=np.uint8),(5,1))
    counter(0,0,dict(winner=pred))
    path = tmp_path/'motion.csv'
    counter.save(path)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==8
    for r in rows:
        assert (r['boxes'],r['voxels'])==('2','4')
        assert float(r['same_class_pct'])==50.
        assert float(r['nonfree_pct'])==75.
        assert float(r['box_avg_same_class_pct'])==pytest.approx(100/3)


def test_exported_fixed_flux_is_restorable():
    head = joint.fp.PathHead('flux')
    head.occupancy = joint.fp.PathHead('dual')
    restored = joint.fp.PathHead.restore('fixed_flux',joint.settings(head))
    assert all(torch.equal(x,restored.state_dict()[k]) for k,x in head.state_dict().items())
