"""Height compatibility tests use independent dense calculations on tiny grids."""
import pytest
import torch

from tools.eval import audit_calibrated_height as a
from tools.eval import run_v95

b, cal = a.b, a.cal


def test_all_aggregate_reports_are_distinct_from_single_models():
    for name, group in run_v95.GROUPS.items():
        jobs = dict(run_v95.stages(name))
        path = run_v95.report_path(name)
        assert path.name not in {k[5:] for k in group}
        assert jobs['report'][jobs['report'].index('--out')+1]==path


def inputs():
    torch.manual_seed(13)
    n,d,h,w = 2,88,2,3
    points = torch.randn(n,d,h,w,3)
    dp = torch.randn(n,d,h,w).softmax(1)
    s = torch.randn(n,17,h,w,requires_grad=True)
    u = torch.randn(n*d*h*w,2)
    v = torch.randn(n*h*w,2,17)
    return points,dp,s,u,v


@pytest.mark.parametrize('mode',cal.MODES)
def test_normalized_semantic_tilt_matches_dense_and_never_mixes_cameras(mode):
    model = cal.CalibratedPrior(mode)
    points,d,s,u,v = inputs()
    dp,uu,vv = model(points,d,s,u,v)
    torch.testing.assert_close(dp,d)
    assert torch.equal(uu[:,:2],u) and torch.equal(vv[:,:2],v)
    with torch.no_grad():
        model.table.copy_(torch.randn_like(model.table))
    dp,uu,vv = model(points,d,s,u,v)
    assert torch.isfinite(dp).all()
    torch.testing.assert_close(dp.sum(1),torch.ones_like(dp[:,0]))
    if mode=='range':
        x = torch.arange(88)*.5+1.25
        f = cal.boundaries(x,True)[None,:,None,None].expand(*d.shape,4)
    else:
        f = cal.boundaries(points[...,2])
    dense = f @ model.table.T
    prior = s.permute(0,2,3,1).softmax(-1)[:,None]
    if mode=='shared':
        prior = torch.full_like(prior,1/17)
    expected = (d.log() + (dense*prior).sum(-1)).softmax(1)
    torch.testing.assert_close(expected,dp)
    if mode=='joint':
        coords = uu[:,2:].view(*d.shape,4)
        energy = torch.einsum('ndhwr,nhwrc->ndhwc',coords,vv[:,2:].view(2,2,3,4,17))
        torch.testing.assert_close(energy,dense-(dense*d[...,None]).sum(1,keepdim=True))
        torch.testing.assert_close((energy*d[...,None]).sum(1),torch.zeros_like(energy[:,0]),atol=2.e-6,rtol=0.)
    else:
        assert uu is u and vv is v
    out = model(points[:1],d[:1],s[:1],u[:len(u)//2],v[:len(v)//2])
    torch.testing.assert_close(dp[:1],out[0])
    dp.square().sum().backward()
    assert model.table.grad.abs().sum()>0
    assert (s.grad is None) == (mode=='shared')


def test_probe_score_and_curvature_match_autograd_and_ignore_unseen():
    torch.manual_seed(8)
    dp = torch.randn(3,5).double().softmax(1)
    q = torch.randn(3,2).double().softmax(1)
    features = torch.randn(3,5,4).double()
    d = torch.tensor([[2,1,0],[3,1,2]])
    c = torch.tensor([[1,0,-1],[0,-1,-1]])
    grad,info,n = a.fit_terms(dp,features,q,d,c)
    def fn(w):
        adjust = (features*(q@w)[:,None]).sum(-1)
        pred = (dp.log()+adjust).log_softmax(1)
        return (pred[0,2]+pred[0,3])/2+pred[1,1]
    z = torch.zeros_like(grad)
    assert n==2
    torch.testing.assert_close(grad,torch.autograd.functional.jacobian(fn,z))
    torch.testing.assert_close(info,-torch.autograd.functional.hessian(fn,z).reshape(8,8))
    assert torch.isfinite(a.fit([(grad,info,n)])).all()


def test_probe_ties_and_receiver_shapes():
    dp = torch.full((1,5),.2)
    row = a.outcomes(dp,torch.tensor([1]),torch.tensor([0,0]),torch.tensor([0,1]))
    assert row[:,2].tolist()==row[:,3].tolist()==[1.,0.]
    x,d,s,u,v = inputs()
    with pytest.raises(ValueError):
        cal.CalibratedPrior('joint')(x,d,s,u[:1],v)
    with pytest.raises(ValueError):
        cal.CalibratedPrior('future')
    with pytest.raises(ValueError):
        cal.coordinates(x[:,:2],True)


def test_paired_queue_and_full_spatial_gradients(monkeypatch):
    assert tuple(run_v95.GROUPS['v111'])==b.HEIGHT_STUDENTS
    assert set(b.HEIGHT_STUDENTS)<=set(b.SURFACE_STUDENTS)
    assert not set(b.HEIGHT_STUDENTS).intersection(b.CITY_TRAIN+b.PRIOR_INPUTS)
    jobs = dict(run_v95.stages('v111'))
    assert 'v96_both' in str(jobs['classes'][1])
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    args = torch.randn(152,256,1,1)*.02, torch.zeros(152)
    feat = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    torch.manual_seed(14)
    base = b.RealV7BenchModel('Real_v96_both',*args).eval()
    for name in b.HEIGHT_STUDENTS:
        torch.manual_seed(14)
        model = b.RealV7BenchModel(name,*args).eval()
        assert not model.requires_prior
        assert sum(p.numel() for p in model.parameters())==150111+68
        torch.testing.assert_close(dict(base.named_parameters()),
            {k:v for k,v in model.named_parameters() if not k.startswith('calibration.')},rtol=0,atol=0)
        torch.testing.assert_close(model(feat,xyz),base(feat,xyz),rtol=1.e-5,atol=2.e-6)
        model.train()
        logits,dp,aux,_ = model.forward_frame(feat,None,xyz,return_aux=True)
        rows = torch.tensor([[0,5,82,7,11],[21,45,25,2,3]])
        loss = logits.square().mean()+dp.square().mean()+aux['p_vg_log'].square().mean()
        (loss+b.surface.pair_loss(aux['joint'],rows,88,12)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.calibration.table.grad.abs().sum()>0
