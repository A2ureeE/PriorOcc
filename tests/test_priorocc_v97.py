"""A real extra 2D input is distinct from an offline target or surface label."""
import json
import pytest
import torch
from PIL import Image
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.predict_priorocc_v8 import manifest_prior


def test_mapped_external_is_not_a_label_veto():
    s = torch.randn(2, 17, 3, 4, requires_grad=True)
    q = torch.zeros_like(s)
    q[:, 7, 0], q[:, 8, 1], q[:, 9, 2] = 1., 1., 1.
    x = bench.pv7.mapped_cityscapes(q)
    assert q[:, 8:10].sum() and not x[:, 8:10].any()
    a = bench.pv7.prior_anchor(s, x)
    torch.testing.assert_close(a[:, :, 1:], s[:, :, 1:], rtol=0, atol=0)
    assert (a[:, 7, 0] > s[:, 7, 0]).all()
    assert (a.softmax(1) >= .5 * s.softmax(1) - 1e-6).all()
    a.square().mean().backward()
    assert torch.isfinite(s.grad).all()


@pytest.mark.parametrize('variant', bench.PNG_STUDENTS)
def test_separate_external_input_and_supervision(monkeypatch, variant):
    monkeypatch.setattr(bench,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(390)
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    m = bench.RealV7BenchModel(variant,*init).eval()
    base = 'Real_v96_both' if variant in bench.NORMALIZED_PRIORS else 'Real_v90_early'
    ref = bench.RealV7BenchModel(base,*init).eval()
    if variant in bench.CAMERA_STUDENTS:
        # The v10 auxiliary head is additional, and is never an external input.
        ref.load_state_dict({k:v for k,v in m.state_dict().items()
                             if not k.startswith('camera_head.')},strict=True)
        assert not m.requires_prior
        with pytest.raises(ValueError):
            m(x,xyz,external=torch.ones(2,17,3,4))
        assert not torch.allclose(m(x,xyz),ref(x,xyz))
        m.camera_transform = torch.zeros_like
        torch.testing.assert_close(m(x,xyz),ref(x,xyz),rtol=0,atol=0)
        return
    ref.load_state_dict(m.state_dict(),strict=True)
    q = torch.zeros(2,17,3,4)
    q[:,7] = 1.
    if variant in bench.LAYOUT_STUDENTS:
        q = bench.pack_prior(q,torch.zeros(2,3,4,2,17))
    if variant in bench.PRIOR_INPUTS:
        with pytest.raises(ValueError,match='external'):
            m(x,xyz)
        torch.testing.assert_close(m(x,xyz,external=q*0),ref(x,xyz),rtol=0,atol=0)
        m.train()
        ref.train()
        y,d,aux,_ = m.forward_frame(x,q,xyz,return_aux=True)
        base,d0,aux0,_ = ref.forward_frame(x,None,xyz,return_aux=True)
        assert not torch.allclose(y,base)
        torch.testing.assert_close(d,d0,rtol=0,atol=0)
        torch.testing.assert_close(aux['s_vis_log'],aux0['s_vis_log'],rtol=0,atol=0)
        assert not torch.allclose(aux['joint'][0],aux['s_vis_log'])
        y.square().mean().backward()
        grad = m.lifter.s_vis.weight.grad
        assert torch.isfinite(grad).all() and grad.abs().sum()>0
    else:
        torch.testing.assert_close(m(x,xyz),ref(x,xyz),rtol=0,atol=0)
        with pytest.raises(ValueError):
            m(x,xyz,external=q)


def test_external_manifest_requires_real_camera_files(tmp_path):
    f = tmp_path/'views.json'
    f.write_text(json.dumps(dict(cams=[{'seg_path':'view.png'}]*6)))
    with pytest.raises(FileNotFoundError):
        manifest_prior(f)
    Image.new('L',(80,45),7).save(tmp_path/'view.png')
    q = manifest_prior(f)
    assert q.shape == (6,17,16,44) and (q[:,7]==1).all()
    f.write_text(json.dumps(dict(cams=[{}]*6)))
    with pytest.raises(ValueError):
        manifest_prior(f)


def test_range_counts_preserve_xyz_and_exclude_invalid():
    import numpy as np
    from tools.eval.audit_prior_ranges import range_id, ranges
    zones = range_id()
    pred = np.full((200, 200, 16), 17, dtype=np.uint8)
    gt = np.full_like(pred, 255)
    mask = np.ones_like(gt, dtype=bool)
    for i, (x, y) in enumerate(((100,100), (151,100), (195,195))):
        gt[x, y, i] = i + 3
        gt[x, y, i + 1] = 10
        mask[x, y, i + 1] = False
    counts = ranges(pred, gt, mask, zones)
    assert counts.sum() == 3
    assert all(counts[i, i + 3, 17] == 1 for i in range(3))
