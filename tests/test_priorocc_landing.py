import pytest
import torch

from tools.eval import eval_real_nuscenes_v7 as b

offset = b.subcell.landing_offset


def fixture():
    n,d,h,w = 12,3,2,4
    xyz = torch.randn(n,d,1,1,3)
    dx,dy = torch.randn_like(xyz),torch.randn_like(xyz)
    pts = xyz + torch.arange(w)[None,None,None,:,None]*dx + torch.arange(h)[None,None,:,None,None]*dy
    p = torch.rand(n,d,h,w).softmax(1)
    a = torch.randn(n,4,d,h,w)
    ids = torch.randperm(p.numel())[::3]
    return pts,p,a,ids


@pytest.mark.parametrize('mode', ['landing','reverse_landing','mean_landing','winner_landing'])
def test_calibrated_offsets_match_dense_reference(mode):
    torch.manual_seed(77)
    pts,p,a,ids = fixture()
    assert not offset(pts,p,a*0.,ids,mode).any()
    dx = (pts[:,:,0,1]-pts[:,:,0,0])*.25
    dy = (pts[:,:,1,0]-pts[:,:,0,0])*.25
    u = torch.stack((-dx-dy,-dx+dy,dx-dy,dx+dy),1)
    q = a.softmax(1)
    if mode=='mean_landing':
        q = (q*p[:,None]).sum(2,keepdim=True)
    if mode=='winner_landing':
        q = torch.zeros_like(a).scatter_(1,a.argmax(1,keepdim=True),1.)
    expected = (u[:,:,:,None,None,:]*q[...,None]).sum(1).reshape(-1,3)[ids]
    torch.testing.assert_close(offset(pts,p,a,ids,mode),
                               -expected if mode=='reverse_landing' else expected)
    assert offset(pts,p,a,ids[:0],mode).shape == (0,3)


def test_wrong_dimensions_and_policy_rejected():
    pts,p,a,ids = fixture()
    with pytest.raises(ValueError):
        offset(pts,p,a,ids,'wrong')
    with pytest.raises(ValueError):
        offset(pts,p,a[:,:3],ids,'landing')


def test_uniform_ownership_preserves_actual_3d_forward(monkeypatch):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(73)
    features = (torch.randn(6,256,3,4), torch.randn(6,256,6,8), torch.randn(6,512,3,4))
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    xyz = torch.rand(6,88,3,4,3)*3
    model = b.RealV7BenchModel('Real_v101_assign',*init).eval()
    with torch.no_grad():
        ref = model(features,xyz)
        for mode in ('landing','reverse_landing','mean_landing','winner_landing'):
            model.landing_probe = mode
            torch.testing.assert_close(model(features,xyz),ref,rtol=0,atol=0)
        model.subcell_probe = 'zero_match'
        with pytest.raises(ValueError):
            model(features,xyz)
        model.subcell_probe = 'clean'
        model.train()
        with pytest.raises(ValueError):
            model(features,xyz)
