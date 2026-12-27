import sys
import shutil
import pytest
import numpy as np
import torch

from tools.eval import verify_v293 as check, arrival_v293 as kernel

fast,slow,hist = check.fast,check.slow,check.hist
pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux') or shutil.which('g++') is None,
                                reason='Temporary native helpers run on Linux with g++')


def track(site,motion,rate,offset=None):
    n = len(site)
    pos = np.zeros((n,2)) if offset is None else np.asarray(offset,dtype=np.float64)
    return hist.Track(np.asarray(site,dtype='i8'),pos,np.asarray(motion,dtype=np.float64).reshape(n,2),
                      np.broadcast_to(rate,(n,)).copy())


def synthetic():
    return [(track([],[],1.),False),
            (track([0,1,2,3,39999],[[0.,0.],[0.,-.8],[0.,-1.6],[0.,-2.4],[5.,5.]],
                   [1.,.5,.75,.4,1.]),False),
            (track([1,201,400,700],[[0.,.25],[.063,.1],[-.5,0.],[-25.,16.]],
                   [.9,.03,.73,1.],[[.4,0.],[0.,0.],[-.4,.4],[0.,-.4]]),True)]


def test_diagonal_touching_groups_and_camera_scores():
    packet = np.zeros((200,200,25),'f2')
    for x,y,label in [(0,199,7),(1,198,7),(1,199,8),(3,1,8),(12,2,1),(199,199,4)]:
        packet[x,y,0] = label
        packet[x,y,1:9] = np.arange(1,9)/16
        packet[x,y,9:] = np.linspace(.5,1.,16)
    parts = fast.regions(packet)
    check.inspect_parts(parts,fast.link.regions(packet))
    assert list(parts.label)==[0,3,6,7,7]
    packet.fill(0)
    check.inspect_parts(fast.regions(packet),fast.link.regions(packet))


def test_indexing_and_ill_formed_packet():
    bad = np.zeros((200,200,25),'f2')
    for v in (-1.,.25,8.5,9.,np.nan):
        bad[3,1,0] = v
        with pytest.raises(ValueError):
            fast.segments(bad)
    with pytest.raises(ValueError):
        fast.segments(bad[:199])
    with pytest.raises(ValueError):
        fast.segments(bad.transpose(1,0,2))
    with pytest.raises(ValueError):
        fast.History().step(bad,None,[0.,.5])


def test_scatter_order_and_arbitrary_collisions():
    for source,past in synthetic():
        check.compare(source,fast.prepare(source,past),slow.prepare(source,'split',past),past)
    pts = np.arange(1000)
    v = np.stack((100-pts//200,100-pts%200),-1)*.8
    source = track(pts,v,.4375)
    check.compare(source,fast.prepare(source),slow.prepare(source,'split'),False)


def test_outside_duplicate_or_malformed_sources_are_refused():
    for sites in ([-1,1],[3,3],[9,1],[0,40000]):
        with pytest.raises(ValueError):
            fast.prepare(track(sites,np.zeros((2,2)),.5))
    with pytest.raises(ValueError):
        fast.prepare(track([0],[[0,1]],1.001))
    with pytest.raises(ValueError):
        fast.prepare(track([0],[[np.nan,1]],.5))


def compare_gpu(volume,source,past):
    a = slow.transfer(volume,slow.prepare(source,'split',past).to('cuda'))
    b = kernel.transfer(volume,source,past)
    mask = a.lookup>=0
    assert torch.equal(mask,b.lookup>=0)
    if b.field.numel()==0:
        assert len(a.field)==0
        return
    p,q = a.field[a.lookup[mask].long()],b.field[b.lookup[mask].long()]
    assert q.isfinite().all() and q.min()>=0.
    assert (q.float().sum(-1)-1.).abs().max()<.001
    torch.testing.assert_close(p,q,atol=.0005,rtol=.0001)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Inference requires CUDA')
def test_sparse_arrival_full_and_missing_background():
    torch.manual_seed(293)
    v = torch.randn((200,200,16,18),device='cuda').softmax(-1).half()
    for source,past in synthetic():
        compare_gpu(v,source,past)
    v.zero_()
    v[...,4] = 1.
    for source,past in synthetic():
        compare_gpu(v,source,past)
