"""CUDA parity of the compacted readout, plus CPU restrictions on its coefficient family."""
import pytest
import numpy as np
import torch

pytest.importorskip('triton')
from tools.eval import certified_v188 as f


def make_config(seed,device='cpu',uniform=False):
    gen = torch.Generator().manual_seed(seed)
    def table():
        t = torch.zeros(5,94)
        if not uniform:
            t.normal_(generator=gen)
            t[:,40:58] = torch.randn(1,18,generator=gen).exp().clamp(.25,4.)
            t[:,:4] = torch.randn(5,4,generator=gen).clamp(-2.,2.).softmax(1)
        else:
            t[:,:4] = .25
            t[:,40:58] = 1.
        return t.to(device)
    return table(),2,table()


@pytest.mark.parametrize('where,val',[(0,0.),(1,.8),(4,500.),(58,-35.),(41,float('nan')),(43,0.),(44,1.5)])
def test_malformed_parameters_rejected(where,val):
    cfg = make_config(35,uniform=True)
    f.prepare(cfg)
    cfg[0][1,where] = val
    with pytest.raises(ValueError):
        f.prepare(cfg)


def test_parameter_and_precision_guards():
    cfg = make_config(44)
    p = f.prepare(cfg)
    assert p[2].shape==(17,) and p[2].isfinite().all() and (p[2]>=0).all()
    for s,mode,g in ((cfg[0],0,cfg[2]),(cfg[0],2,None),(cfg[0].half(),2,cfg[2]),
                     (cfg[0].t().contiguous().t(),2,cfg[2])):
        with pytest.raises(ValueError):
            f.prepare((s,mode,g))
    with pytest.raises(ValueError):
        f.describe(torch.randn(3,3,4,18),p,True)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Needs CUDA')
@pytest.mark.parametrize('kind',['peaked','uniform','free','tie','occupied','alternating'])
def test_compacted_gpu_matches_full_on_boundaries_and_ties(kind):
    from tools.eval.benchmark_v188 import debug,full
    cfg = make_config(188,'cuda',uniform=kind not in ('peaked','uniform'))
    p = f.prepare(cfg)
    gen = torch.Generator(device='cuda').manual_seed(19)
    def obs(t):
        val = torch.randn(23,19,5,18,generator=gen,device='cuda')
        if kind in ('peaked','uniform'):
            return (val*(13. if kind=='peaked' else .2)).softmax(-1).half()
        val.zero_()
        if kind=='alternating':
            val[(t+1)%2::2,...,4] = 1.
            val[t::2,...,17] = 1.
        elif kind=='occupied':
            val[...,13] = 1.
        elif kind=='free':
            val[...,17] = 1.
        elif kind=='tie':
            val[...,7] = .5
            val[...,17] = .5
        return val.half()
    pair = (obs(0),obs(1))
    for joint in (True,False):
        a,b = [f.describe(x,p,joint) for x in pair]
        for gap in (0.,1.15,200.):
            motion = np.eye(4)
            motion[0,3] = gap
            dense = full.predict(pair,motion,cfg,False)
            solved = debug(pair,motion,p,a,b,joint,dense)
            if kind=='free':
                assert all(v==dense[0].numel() for v in solved)
            if kind=='tie' or (kind=='occupied' and not joint):
                assert not any(solved)
            if kind=='occupied' and joint and not gap:
                assert all(v==dense[0].numel() for v in solved)
        with pytest.raises(ValueError):
            f.predict(pair,motion,p,(a,b.half()),joint)
