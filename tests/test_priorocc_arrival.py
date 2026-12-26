import json

import numpy as np
import pytest
import torch

from tools.eval import forecast_paths as fp
from tools.eval import arrival_head as ah


def test_pillar_summary_and_registered_changes():
    old = torch.zeros(2,2,16,18)
    old[1,1,2,4] = .75
    old[0,1,3,7] = .9
    now = torch.zeros_like(old)
    now[0,1,2,17] = .6
    m = torch.tensor([3,-1,1,0])
    x = ah.features((old,now),m)
    assert x.shape==(2,2,130)
    assert x[0,0,65+4]==x[0,0,65+17+2]==.75
    assert x[1,0,65+7]==x[1,0,65+33+3]==.9
    assert x[0,1,49+2]==.6 and not x[0,1,65:].any()
    assert not ah.features((old,now),m,True)[...,65:].any()


def test_spatial_alignment_height_and_gradient():
    x = torch.arange(2*3*4*5*33.).reshape(2,3,4,5,33).requires_grad_()
    source = torch.full((2,5,2),6)
    source[0,1,0] = -1
    z = torch.full_like(source,8)
    selected = ah.select(x,source,z)
    assert not selected[0,1,0].any()
    torch.testing.assert_close(selected[1,3,1,:17],x[1,1,2,3,:17])
    assert selected[1,3,1,17]==x[1,1,2,3,25]
    selected.sum().backward()
    assert x.grad[1,1,2,3,25]==2 and x.grad[0,1,2,1,8]==1


@pytest.mark.parametrize('mode',ah.MODES)
def test_initial_identity_restore_and_temporal_control(mode):
    torch.manual_seed(0)
    net = ah.Update(mode).eval()
    x = torch.randn(2,7,9,130)
    assert not net(x).any()
    with torch.no_grad():
        list(net.parameters())[-1].normal_()
        if mode!='pillar_bias':
            net.head[-1].weight.normal_()
    cloned = ah.Update.restore(mode,json.loads(json.dumps(net.record()))).eval()
    torch.testing.assert_close(net(x),cloned(x))
    perturbed = x.clone()
    perturbed[...,65:] += 20.
    assert torch.equal(net(x),net(perturbed)) == (mode!='pillar_time')


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Triton on CUDA')
def test_fused_pillar_scores_and_invalid_sites():
    from tools.eval import path_kernel
    torch.manual_seed(28)
    pose = np.eye(4)
    pose[:2,3] = [-1.25,1.08]
    obs = tuple(torch.randn(13,17,16,18,device='cuda').softmax(-1).half() for _ in range(2))
    with torch.no_grad():
        for mode in ('pillar_time','pillar_bias'):
            net = ah.Update(mode)
            if mode=='pillar_time':
                net.head[-1].weight.normal_()
                net.head[-1].bias.normal_()
            else:
                net.shift.normal_()
            head = fp.PathHead.restore(mode,dict(base=fp.PathHead('dual').record(),
                                               update=net.record())).eval().cuda()
            cfg = path_kernel.prepare(head)
            for first in (True,False):
                pred = path_kernel.predict(obs,pose,cfg,first)
                seen = (torch.zeros_like(obs[0]),obs[1]) if first else obs
                xy = ah.features(seen,fp.indices(pose,0,13,17,'cuda')[:,1],first)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    update = head.update(xy[None])
                v = torch.arange(13*17*16,device='cuda')
                links = [fp.indices(pose,j,13,17,'cuda') for j in range(5)]
                delta = ah.select(update,torch.stack([m[v//16,0] for m in links])[None],
                                  (v%16).expand(1,5,-1))
                for j,m in enumerate(links):
                    scores = head(fp.query(seen,m),j,pillar=delta[0,j])
                    best = scores.gather(1,pred[j].long().reshape(-1,1)).flatten()
                    assert (scores.max(1).values-best).max()<1e-5


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Triton on CUDA')
def test_fixed_mask_and_change_removal_are_literal_interventions():
    from tools.eval import path_kernel as fast
    torch.manual_seed(139)
    x = tuple(torch.randn(12,11,16,18,device='cuda').softmax(-1).half() for _ in range(2))
    step = np.eye(4)
    step[:2,3] = [1.55,-.7]
    base = fp.PathHead('dual').record()
    bias = ah.Update('pillar_bias')
    net = ah.Update('pillar_time')
    with torch.no_grad():
        bias.shift.normal_()
        net.head[-1].weight.normal_()
        net.head[-1].bias.normal_()
    payload = dict(base=base,update=net.record(),mask_shift=bias.record()['shift'])
    def labels(mode, rec):
        head = fp.PathHead.restore(mode,rec).eval().cuda()
        return fast.predict(x,step,fast.prepare(head))
    dual = labels('dual',base)
    fixed = labels('pillar_dual_mask',payload)
    torch.testing.assert_close(dual==17,fixed==17)
    a = labels('pillar_bias',dict(base=base,update=bias.record()))
    b = labels('pillar_bias_mask',payload)
    torch.testing.assert_close(a==17,b==17)
    changed = labels('pillar_time',payload)
    both = (changed!=17)&(b!=17)
    torch.testing.assert_close(changed[both],b[both])
    blank = fp.PathHead.restore('pillar_blank',payload)
    features = torch.randn(1,12,11,130)
    features[...,65:]=0
    torch.testing.assert_close(net.eval()(features),blank.update.eval()(features))
