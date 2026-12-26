import pytest
import torch

from tools.eval import audit_transfer_directions as audit


def test_only_unlabeled_are_unknown():
    x = torch.zeros(6,17,1,4)
    s = torch.zeros_like(x)
    s[:,7,0,0]=1
    s[:,4,0,1]=1
    s[:,11,0,2]=1
    q = torch.zeros(6,19,1,4)
    q[:,0,0,:3]=1
    q[:,11,0,3]=1
    rows = list(audit.measure(x,q,s))
    d = {(m,k):v for m,k,v in rows}
    assert d['binary','pedestrian'][1]>0
    assert d['both','pedestrian'][1]==0
    assert d['guard','background'][1]==pytest.approx(d['binary','background'][1])
    assert d['both','unknown'][2]==6
    assert d['both','all'][3]==pytest.approx(0,abs=1.e-5)
    assert d['both','all'][0]==24
