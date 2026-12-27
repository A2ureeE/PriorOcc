"""Geometry, label axes and causal score assembly for the frozen comparison."""
import csv
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tools.eval import reference_v207 as ref, score_v207 as score


def raw_frame():
    world = np.stack([np.eye(4) for _ in range(7)])
    world[:,0,3] = np.arange(7)*2.
    k = np.stack([np.diag([800.,800.,1.]) for _ in range(6)])
    return dict(world=world,K=k,static=np.stack([np.eye(4)]*6),
                s2e=np.linalg.inv(world[6])@world[:6])


def test_native_endpoints_and_camera_clock():
    raw = raw_frame()
    native = ref.frustum(raw,'public','cpu')
    assert native.shape==(6,88,16,44,3)
    torch.testing.assert_close(native[0,0,0,0],torch.tensor([0.,140/.44/800,1.]))
    torch.testing.assert_close(native[2,-1,-1,-1],
                               torch.tensor([4.+44.5*703/.44/800,44.5*395/.44/800,44.5]))
    torch.testing.assert_close(native,ref.frustum(raw,'floor','cpu'))
    lidar = ref.frustum(raw,'lidar','cpu')
    torch.testing.assert_close(lidar,ref.frustum(raw,'lidar_floor','cpu'))
    torch.testing.assert_close(lidar+torch.tensor([12.,0.,0.]),native,atol=5.e-6,rtol=1.e-6)
    with pytest.raises(ValueError):
        ref.frustum(raw,'unknown','cpu')


def test_pixel_centers_and_physical_intrinsics():
    raw = raw_frame()
    for mode,sy,crop in [('cell',.44,140.),('student',256./900,0.)]:
        pts = ref.frustum(raw,mode,'cpu')
        for v,d,y,x in [(0,0,0,0),(1,37,9,33),(5,87,15,43)]:
            z = 1.25+.5*d
            u0,v0 = (x*16+8)/.44-.5,(y*16+8+crop)/sy-.5
            torch.testing.assert_close(pts[v,d,y,x],torch.tensor([
                z*u0/800+2*(v-6),z*v0/800,z]),atol=1.e-5,rtol=1.e-6)


@pytest.mark.parametrize('truncate',[True,False])
def test_pool_collisions_gradients_and_xyz(truncate):
    x = torch.tensor([[2.,4.],[1.,-5.]]).reshape(2,2,1,1).requires_grad_()
    p = torch.tensor([[.25,.75],[.6,.4]]).view(2,2,1,1).requires_grad_()
    pts = torch.tensor([[-3.1,12.2,0.],[-3.1,12.2,-2.],[-3.1,12.2,0.],
                        [42.,0.,0.]]).view(2,2,1,1,3)
    out = ref.pool(pts,p,x,truncate=truncate)
    assert out.shape==(1,2,200,200)
    weight = 1. if truncate else .25
    expected = weight*x[0,:,0,0]+.6*x[1,:,0,0]
    torch.testing.assert_close(out[0,:,130,92],expected)
    assert torch.count_nonzero(out)==2
    out.sum().backward()
    torch.testing.assert_close(p.grad.reshape(2,2),torch.tensor([[6.,6.*truncate],[-4.,0.]]))
    torch.testing.assert_close(x.grad[:,:,0,0],torch.tensor([[weight,weight],[.6,.6]]))


def test_low_half_open_boundary():
    p = torch.ones(1,9,1,1)
    f = torch.ones(1,1,1,1)
    xyz = torch.tensor([[-40.,0.,-1.],[-40.3,0.,0.],[-40.5,0.,0.],[0.,40.,0.],
                        [40.,0.,0.],[0.,0.,-7.3],[0.,0.,-7.5],[0.,0.,5.39],
                        [0.,0.,5.5]]).view(1,9,1,1,3)
    assert ref.pool(xyz,p,f,truncate=True).sum()==4
    assert ref.pool(xyz,p,f,truncate=False).sum()==2


def test_count_protocol_distinguishes_now_and_anchor(tmp_path):
    native = SimpleNamespace(scenes=['a','a'],ids=[9,10],anchors={1},
                             rows={9:{'token':'x'},10:{'token':'y'}})
    c = np.zeros((2,2,5,18,18),np.int32)
    c[:,0,0,4,4] = 17
    c[:,1,:,4,17] = 4
    result = score.summarize(tmp_path,c,native,[0,1],('normal','copy'))
    assert result['normal']['now']>0 and result['normal']['anchor']==0.
    assert result['normal']==result['copy']
    with (tmp_path/'metrics.csv').open() as file:
        assert len(list(csv.DictReader(file)))==24
    with np.load(tmp_path/'counts.npz',allow_pickle=False) as saved:
        np.testing.assert_array_equal(c,saved['cm'])
    c[1,1,1,4,17] = 3
    with pytest.raises(ValueError):
        score.summarize(tmp_path,c,native,[0,1],('normal','copy'))
