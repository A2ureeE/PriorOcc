import runpy
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import pytest
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.priorocc_surface_pairs import assignment_margin

read = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                      'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'))['load_segmentation']


def test_same_histogram_reversed_ownership(tmp_path):
    im = np.full((256, 704), 255, np.uint8)
    im[:16, :8], im[:16, 8:16] = 7, 15
    im[16:32, :8], im[16:32, 8:16] = 7, 8
    f = tmp_path/'q.png'
    Image.fromarray(im).save(f)
    q, v = read(f, with_layout=True)
    assert v[0, 0, 0, 7] == -.25 and v[0, 0, 0, 15] == .25
    assert not v[0, 0, 1].any() and not v[1:].any()
    im[:, :16] = im[:, :16][:, ::-1]
    Image.fromarray(im).save(f)
    q2, v2 = read(f, with_layout=True)
    np.testing.assert_array_equal(q, q2)
    np.testing.assert_array_equal(v, -v2)


def test_pair_assignment_uses_matching_horizontal_neighbours():
    # Near mass on the left and far on the right, same central histogram.
    p = torch.tensor([[[[.9,.5,.1]],[[.1,.5,.9]]]], requires_grad=True)
    xy = torch.zeros(1,1,3,2,17)
    xy[0,0,1,0,7], xy[0,0,1,0,15] = -.25,.25
    pairs = torch.tensor([[1,0,1,7,15]])
    u, v = bench.pv7.layout_factors(p, xy)
    original = assignment_margin(u, v, 1., pairs, 2, 3)
    flipped = assignment_margin(*bench.pv7.layout_factors(p, xy, True), 1., pairs, 2, 3)
    assert original.item() > 0 and torch.equal(original, -flipped)
    original.sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
    assert not bench.pv7.layout_factors(torch.full_like(p,.5), xy)[0].any()


def test_joint_corruption_does_not_leave_position_labels_behind():
    q = torch.zeros(1,17,1,1)
    q[:,7],q[:,11] = .25,.75
    xy = torch.zeros(1,1,1,2,17)
    xy[...,0,7],xy[...,0,11] = .375,-.125
    packed = bench.pack_prior(q, xy)
    merged = bench._corrupt_val_seg(packed.reshape(-1,17,1,1),'local_vru_miss')
    prior, centres = bench.unpack_prior(merged.reshape_as(packed))
    assert prior[0,11] == 1. and not prior[0,7] and not centres.any()
    p, loc = bench.unpack_prior(packed)
    torch.testing.assert_close(p,q)
    torch.testing.assert_close(loc,xy)


@pytest.mark.parametrize('variant',bench.LAYOUT_STUDENTS)
def test_same_weights_zero_layout_and_auxiliary_pair_gradient(variant,monkeypatch):
    monkeypatch.setattr(bench,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(98)
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    m = bench.RealV7BenchModel(variant,*init).eval()
    ref = bench.RealV7BenchModel('Real_v98_norm' if variant=='Real_v98_combined'
                                else 'Real_v97_prior',*init).eval()
    ref.load_state_dict(m.state_dict(),strict=True)
    q = torch.zeros(2,17,3,4)
    q[:,7],q[:,15] = .5,.5
    xy = torch.zeros(2,3,4,2,17)
    xy[...,0,7],xy[...,0,15] = -.25,.25
    packed = bench.pack_prior(q,xy)
    torch.testing.assert_close(m(x,xyz,external=bench.pack_prior(q,xy*0)),ref(x,xyz,external=q))
    assert not torch.allclose(m(x,xyz,external=packed),m(x,xyz,external=bench.pack_prior(q,-xy)))
    m.train()
    _,_,aux,_ = m.forward_frame(x,packed,xyz,return_aux=True)
    assert aux['joint'][2].size(1)==4
    pairs = torch.tensor([[1,0,1,7,15],[2,3,5,15,7]])
    loss = bench.surface.pair_loss(aux['joint'],pairs,88,12)
    loss.backward()
    grad = m.depth_conv.weight.grad
    assert torch.isfinite(grad).all() and grad[:88].abs().sum()>0


def test_runner_does_not_reuse_any_output():
    from tools.eval.run_v95 import stages
    for experiment in ('v95','v96','v97','v98'):
        paths = [cmd[cmd.index('--out')+1] for _,cmd in stages(experiment) if '--out' in cmd]
        assert len(paths) == len(set(paths))


def test_live_prior_maps_sky_and_road():
    from tools.eval.bench_live_prior import live_histogram
    logits = torch.zeros(2,19,8,8).repeat_interleave(3,0)
    logits[:3,10] = 1.
    logits[3:,0] = 1.
    q = live_histogram(logits,900,1600)
    assert q.shape == (6,17,16,44)
    assert not q[:3].any() and (q[3:,11] == 1).all()


@pytest.mark.parametrize('shape',[(900,1600),(128,224)])
def test_live_sampler_matches_two_resizes_and_legacy_png(tmp_path,shape):
    from tools.eval.bench_live_prior import live_histogram, seg
    rng = torch.Generator().manual_seed(508)
    logits = torch.randn(6,19,128,128,generator=rng)
    labels = logits.argmax(1).byte().numpy()
    pairs = []
    for i,x in enumerate(labels):
        path = tmp_path/f'{i}.png'
        y = seg.cv2.resize(x,shape[::-1],interpolation=seg.cv2.INTER_NEAREST)
        Image.fromarray(seg.LEGACY[y]).save(path)
        pairs.append(read(path,with_layout=True))
    q, offsets = map(lambda a:torch.from_numpy(np.stack(a)),zip(*pairs))
    q = bench.pv7.mapped_cityscapes(q)
    torch.testing.assert_close(live_histogram(logits,*shape),q,rtol=0,atol=0)
    torch.testing.assert_close(live_histogram(logits,*shape,layout=True),
                               bench.pack_prior(q,offsets),rtol=0,atol=2.e-5)
