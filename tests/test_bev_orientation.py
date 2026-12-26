"""A BEV frame change must preserve the pairing of input, target and gradient."""
import pytest
import torch

from tools.eval import bev_orientation as view, run_spatial_screen as screen
from tools.eval import eval_real_nuscenes_v7 as b


def test_action_schedule_covers_orbit_and_never_affects_loader_rng():
    for mode,k in [('mirror',2),('orbit',8)]:
        codes = view.schedule(mode,301,k,4)
        assert (codes==view.schedule(mode,301,k,4)).all()
        assert all(sorted(col)==list(range(k)) for col in codes.T)
    with pytest.raises(ValueError):
        view.schedule('other',1,1,1)


@pytest.mark.parametrize('code',range(8))
def test_xyz_network_layout_and_gradients(code):
    class Toy:
        training = True
        def __call__(self,a,b,hist_compact,return_aux):
            assert hist_compact is None and return_aux
            return (a*b).permute(0,3,2,1)[...,None],dict(p_vg_log=a[:,:,::1,::1])
    v = torch.arange(2*2*8*8,dtype=torch.float32).reshape(2,2,8,8).requires_grad_()
    w = torch.randn_like(v)
    y,aux = view.in_frame(Toy(),v,w,code)
    torch.testing.assert_close(y,(v*w).permute(0,3,2,1)[...,None])
    torch.testing.assert_close(aux['p_vg_log'],v)
    y.sum().backward()
    torch.testing.assert_close(v.grad,w)


def test_train_only_and_same_initialization(monkeypatch):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(33)
    model = b.RealV7BenchModel('Real_v109_both',torch.randn(152,256,1,1)*.02,torch.zeros(152))
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    model.eval()
    with torch.no_grad():
        before = model(x,xyz)
        model.training_view = 5
        torch.testing.assert_close(model(x,xyz),before,atol=0.,rtol=0.)
    model.train()
    y,dp,aux,_ = model.forward_frame(x,None,xyz,return_aux=True)
    loss = y.square().mean()+aux['p_vg_log'].square().mean()+dp.square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_queue_generates_consistent_variant_seed_and_report_paths():
    for version,cfg in screen.EXPERIMENTS.items():
        jobs = dict(screen.stages(version))
        for arm,(name,extra) in cfg['cases'].items():
            train = jobs[arm+'_train']
            assert train[train.index('--variants')+1]=='Real_'+name
            assert 'Real_'+name in b.STUDENT_VARIANTS
            assert jobs[arm+'_fit'][1:1+len(cfg['seeds'])]==screen.weights(version,arm)
            assert all(path.parent==train[train.index('--save-dir')+1] for path in screen.weights(version,arm))
            assert arm+'_jpeg' in dict(screen.replay(version,[arm]))
        assert 'summary' not in cfg['cases']
