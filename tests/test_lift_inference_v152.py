from types import SimpleNamespace
import pytest
import torch

pytest.importorskip('triton')
from tools.eval import lift_inference_v152 as fast
from tools.eval import train_camera_mini as train


def test_unpacked_pillar_channels_and_empty_sites():
    image = torch.zeros(40000,64)
    rows = torch.zeros(40000,72)
    j = 201
    image[j,11] = 3
    rows[j,0] = .2
    rows[j,2] = .4
    rows[j,4] = .1
    rows[j,8] = .05
    rows[j,12] = .6
    rows[j,16] = .3
    rows[j,20] = .15
    rows[j,37] = .32
    rows[j,54] = .75
    rgb,compact = fast.unpack(image,rows)
    assert rgb[0,11,1,1]==3 and compact[0,:,0,0].count_nonzero()==0
    point = compact[0,:,1,1]
    assert point[0].item()==pytest.approx(.2/.65)
    assert point[1].item()==pytest.approx(.1/.25)
    assert point[20].item()==pytest.approx(.15/.25)
    assert point[37].item()==pytest.approx(.32/.45)
    assert point[54].item()==pytest.approx(.75)


def test_forbidden_inputs_and_training():
    for args in [dict(training=True,variant='Real_v96_both'),
                 dict(training=False,variant='Real_v135_joint')]:
        with pytest.raises(ValueError):
            fast.FusedSpatial(SimpleNamespace(**args))
    with pytest.raises(ValueError):
        fast.support(torch.zeros(6,88,1,2,3),torch.zeros(6,88,1,2))


@torch.no_grad()
def compare_kernel(device,simulate=False):
    b = train.b
    torch.manual_seed(152)
    n,d,h,w = 6,88,2,4
    dims = (n,d,h,w)
    normal = lambda *s:torch.randn(*s,device=device)
    points = normal(*dims,3)*4.
    points[0,:,0,0,0] = -40.0001
    points[0,:,0,1,0] = -40.
    points[0,:,0,2,1] = 40.
    points[0,:,0,3,2] = 5.4
    points[1,:8,0,0] = 0.
    points[1,:,1,1] = 0.
    p = normal(*dims)
    p[1,:,1,1] = 0.
    p = p.softmax(1)
    ctx = normal(n,64,h,w)
    s = normal(n,17,h,w)
    u,v = normal(p.numel(),2),normal(n*h*w,2,17)
    basis = b.pv6.LearnableVerticalBasis(4,16,(-1.,5.4)).to(device)
    layer = b.pv7.JointEnergyLifterV7(64,17,d,rank=2).to(device)
    original = b.pv7.lift_compact_v7(points,p,ctx,None,basis,b.GRID_CFG,
        lifter_pack=(s,None,u,v,layer))
    if simulate:
        live = torch.empty(p.numel(),dtype=torch.int32)
        grid = torch.empty_like(live)
        length = torch.zeros(1,dtype=torch.int32)
        xy = ((points[...,:2]+40.)/.4).floor().int().contiguous()
        fast._compact[(fast.triton.cdiv(p.numel(),256),)](
            p,p.argmax(1).int(),points,xy,live,grid,length,p.numel(),h*w,d,256)
        image,rows = torch.zeros(40000,64),torch.zeros(40000,72)
        fast._pool[(fast.triton.cdiv(int(length),16),)](
            p,p.cumsum(1),points,live,grid,length,u,v,s.permute(0,2,3,1).contiguous(),
            layer.j_scale,ctx.permute(0,2,3,1).contiguous(),basis.ctrs,basis.sigs(),
            image,rows,h*w,d,16)
        packed = fast.unpack(image,rows)
    else:
        from tools.eval.bench_rgb_lift_v152 import assert_support
        assert assert_support(p,points)>0
        packed = fast.fused(points,p,ctx,s,u,v,basis,layer.j_scale)
    for a,c in zip(original,packed):
        torch.testing.assert_close(a,c,rtol=2.e-5,atol=2.e-4)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA fast path')
def test_random_cuda_lift_is_equivalent_with_boundaries_and_collisions():
    compare_kernel('cuda')
