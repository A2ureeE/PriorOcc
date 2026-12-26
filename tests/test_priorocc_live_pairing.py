import pytest
import torch
from tools.eval.audit_live_pairing import transform
from tools.eval import forecast_paths as fp


@pytest.mark.parametrize('mode',['ray','column'])
def test_matching_marginals_by_group(mode):
    torch.manual_seed(11)
    pixel = torch.tensor([0,0,1,1,2,2,3,3])
    col = torch.tensor([0,1,2,3,0,1,2,3])
    q = torch.rand(8,17).softmax(-1)
    mass = torch.rand(8)
    x = transform(mode,q,mass,pixel,6,col,4)
    group = pixel if mode=='ray' else col
    for i in range(4):
        mask = group==i
        torch.testing.assert_close(x[mask][0],x[mask][1])
        torch.testing.assert_close((x[mask]*mass[mask,None]).sum(0),(q[mask]*mass[mask,None]).sum(0))
    assert not torch.allclose(q,x)
    torch.testing.assert_close(x.sum(1),q.sum(1))
    for m in ('vru_road','class_cycle'):
        y = transform(m,q,mass,pixel,6,col,4)
        torch.testing.assert_close(y.sum(1),q.sum(1))
        if m=='vru_road':
            assert not y[:,[2,6,7]].any()


def test_live_pairing_preserves_depth_and_visual_inputs(monkeypatch):
    bench = fp.tr.bench
    monkeypatch.setattr(bench,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(145)
    model = bench.RealV7BenchModel('Real_v90_early',torch.randn(152,256,1,1)*.02,torch.zeros(152)).eval()
    x = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*4
    captures = []
    def collect(_,args):
        captures.append(args[0].detach())
    handle = model.net.stem_vg[0].register_forward_pre_hook(collect)
    with torch.no_grad():
        ref,d,_,_ = model.forward_frame(x,None,xyz,batch_size=2)
        for mode in ('ray','column','class_cycle'):
            model.live_transform = lambda *args: transform(mode,*args)
            changed,depth,_,_ = model.forward_frame(x,None,xyz,batch_size=2)
            torch.testing.assert_close(depth,d,rtol=0,atol=0)
            torch.testing.assert_close(captures[-1],captures[0],rtol=0,atol=0)
            assert (changed-ref).abs().max()>0
    handle.remove()


def test_column_interventions_separate_height_means_from_peaks(monkeypatch):
    bench = fp.tr.bench
    monkeypatch.setattr(bench,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(50)
    model = bench.RealV7BenchModel('Real_v90_early',torch.randn(152,256,1,1)*.02,torch.zeros(152)).eval()
    x = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*3
    inside = {}
    def capture(module,args):
        inside[mode] = args[0]
    hook = model.net.sem_embed.register_forward_pre_hook(capture)
    with torch.no_grad():
        for mode in ('clean','column','column_rows','column_peak'):
            model.live_transform = None if mode=='clean' else lambda *args:transform(mode,*args)
            model.forward_frame(x,None,xyz,batch_size=2)
    hook.remove()
    for name,left,right in [('column_rows','column','clean'),('column_peak','clean','column')]:
        torch.testing.assert_close(inside[name][:,:34],inside[left][:,:34],rtol=0,atol=0)
        torch.testing.assert_close(inside[name][:,34:],inside[right][:,34:],rtol=0,atol=0)
        assert not torch.allclose(inside[name],inside['clean'])
