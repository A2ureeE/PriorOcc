"""Independent checks of the public BEVStereo conventions, with an optional real CPU window."""
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tools.eval import stereo_v276 as m


CHECKPOINT = Path('work_dirs/flashocc-r50-4d-stereo-256x704.pth')


@pytest.fixture(scope='module',autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def poses():
    out = []
    for t in range(3):
        world = np.tile(np.eye(4),(7,1,1))
        world[:,0,3] = 1000.052134+t*3.652123+np.arange(7)*.01245
        world[:,1,3] = 2000.098765-t*.334543+np.arange(7)*.01478
        for j in range(7):
            angle = .04*t-.004*j
            c,s = np.cos(angle),np.sin(angle)
            world[j,:2,:2] = [[c,-s],[s,c]]
        rigid = np.tile(np.eye(4),(6,1,1))
        rigid[:,0,3] = 1.+np.arange(6)/5
        rigid[:,2,3] = 1.6
        rigid[:,1:3,1:3] = [[0.,-1.],[1.,0.]]
        k = np.tile(np.array([[1200.+t,0.,780.],[0.,1203.+t,460.],[0.,0.,1.]]),(6,1,1))
        out.append(dict(K=k,static=rigid,world=world))
    return out


def test_adjacency_follows_dataset_global_clamp_and_current_fallback():
    scenes = ['a','a','a','b','b','b','b']
    assert [m.history_indices(scenes,i) for i in range(len(scenes))] == [
        (0,0,0),(1,0,0),(2,1,0),(3,3,3),(4,3,4),(5,4,3),(6,5,4)]
    with pytest.raises(IndexError):
        m.history_indices(scenes,-1)
    with pytest.raises(IndexError):
        m.history_indices(scenes,len(scenes))


def test_normalize_reverses_archive_rgb_once():
    rgb = torch.tensor([70,100,210],dtype=torch.uint8).expand(6,256,704,3)
    value = m.normalize(rgb,'cpu')
    expected = torch.tensor([(210-123.675)/58.395,(100-116.28)/57.12,(70-103.53)/57.375])
    torch.testing.assert_close(value[3,:,216,669],expected)
    with pytest.raises(ValueError):
        m.normalize(rgb.float(),'cpu')


def test_current_intrinsics_both_bevs_and_two_distinct_stereo_pairs():
    frames = poses()
    c = m.geometry(frames)
    assert c.sensor2key.shape==c.curr2adj.shape==(2,6,4,4)
    assert c.mlp.shape==(6,27)
    torch.testing.assert_close(c.k,torch.tensor(frames[0]['K']).float())
    w = np.stack([f['world'] for f in frames]).astype('f').astype('d')
    e = np.stack([f['static'] for f in frames]).astype('f').astype('d')
    origin = w[0,0]
    for t in range(2):
        for j in range(6):
            current = w[t,j]@e[t,j]
            adjacent = w[t+1,j]@e[t+1,j]
            np.testing.assert_allclose(c.sensor2key[t,j],np.linalg.solve(origin,current),atol=2.e-6)
            np.testing.assert_allclose(c.curr2adj[t,j],np.linalg.solve(adjacent,current),atol=2.e-6)
    torch.testing.assert_close(c.mlp[:,15:],c.sensor2key[0,:,:3,:].reshape(6,12))
    torch.testing.assert_close(c.mlp[1,:15],torch.tensor([1200.,1203.,780.,460.,.44,0.,0.,0.,.44,-140.,
                                                       1.,0.,0.,1.,1.]))
    later = m.geometry(frames,'lidar')
    assert not torch.equal(c.sensor2key,later.sensor2key)
    torch.testing.assert_close(c.curr2adj,later.curr2adj,rtol=0,atol=0)
    frames[2]['world'][3,1,3] += 1.
    changed = m.geometry(frames)
    assert torch.equal(c.curr2adj[0],changed.curr2adj[0])
    assert not torch.equal(c.curr2adj[1],changed.curr2adj[1])
    assert torch.equal(c.sensor2key,changed.sensor2key)
    with pytest.raises(ValueError):
        m.geometry(frames[:2])
    with pytest.raises(ValueError):
        m.geometry(frames,'unknown')


@pytest.mark.parametrize('step',[4,16])
def test_sid_and_endpoint_frustum(step):
    grid = m.frustum(step)
    assert grid.shape==(88,256//step,704//step,3)
    expected = np.geomspace(1.,44.,88)
    np.testing.assert_allclose(grid[:,0,0,2],expected,rtol=5.e-7)
    torch.testing.assert_close(grid[0,0,0],torch.tensor([0.,0.,1.]))
    torch.testing.assert_close(grid[-1,-1,-1],torch.tensor([703.,255.,44.]))
    assert grid[1,0,0,2]<1.05
    torch.testing.assert_close(m.unaugment(grid)[0,0,0],torch.tensor([0.,140./.44,1.]))


def test_stereo_grid_is_forward_to_previous_and_preserves_invalid_mask():
    intrin = torch.tensor([[[1200.,0.,775.],[0.,1210.,440.],[0.,0.,1.]]])
    pose = torch.eye(4)[None]
    pose[0,:3,3] = torch.tensor([.25,-.02,-2.])
    cropped = m.frustum(4)[::8,::10,::15]
    result = m.stereo_grid(m.unaugment(cropped),intrin,pose)
    uvz = cropped.double()
    f = intrin[0].double()
    pixel = (uvz-uvz.new_tensor([0.,-140.,0.]))/uvz.new_tensor([.44,.44,1.])
    a = torch.cat([pixel[...,:2],torch.ones_like(pixel[...,2:])],-1)
    real = (a@torch.linalg.inv(f).T)*pixel[...,2:]+pose[0,:3,3].double()
    previous = real@f.T
    prev_pixel = previous[...,:2]/previous[...,2:]
    prev_pixel = prev_pixel*.44+prev_pixel.new_tensor([0.,-140.])
    expected = prev_pixel/prev_pixel.new_tensor([703.,255.])*2.-1.
    expected[real[...,2]<1.e-3] = -2.
    torch.testing.assert_close(result[0],expected.float(),rtol=2.e-5,atol=2.e-6)
    assert (result[0,0]==-2.).all()


def test_original_cost_bias_tests_the_last_groups_first_channel_even_inside_image():
    prev = torch.zeros(1,8,2,2)
    prev[:,4,:,1] = 1.
    now = torch.zeros_like(prev)
    grid = torch.zeros(1,2,2,2,2)
    grid[:,0,:,:,0] = -1.
    grid[:,1,:,:,0] = 1.
    cost = m.cost_volume(prev,now,grid)
    expected = torch.softmax(torch.tensor([-5.,-1.]),dim=0)
    torch.testing.assert_close(cost[0,:,0,0],expected)
    assert prev[0,4,0,1]==1.
    torch.testing.assert_close(cost.sum(1),torch.ones(1,2,2))


def test_four_channel_absolute_difference_matches_full_resampling():
    rng = torch.Generator().manual_seed(276)
    prev,current = (torch.randn(2,12,4,6,generator=rng) for _ in range(2))
    grid = torch.rand(2,7,4,6,2,generator=rng)*3.-1.5
    sampled = F.grid_sample(prev,grid.reshape(2,28,6,2),align_corners=True).reshape(2,12,7,4,6)
    distance = (current[:,:,None]-sampled).abs().sum(1)
    distance[sampled[:,8]==0] += 5.
    torch.testing.assert_close(m.cost_volume(prev,current,grid),(-distance).softmax(1),rtol=1.e-5,atol=1.e-6)


def test_pool_preserves_yx_order_subfloor_truncation_and_view_assignment():
    points = torch.tensor([[-40.1,-39.4,-1.2],[-40.5,-39.4,0.],[0.,0.,-7.41],[40.,0.,0.],
                           [-40.1,-39.4,0.],[.1,-39.4,0.],[.1,-39.4,5.41],[.1,-39.4,1.]])
    p = torch.tensor([1.,2.,3.,4.,5.,6.,7.,8.]).view(2,2,1,2)
    v = torch.tensor([1.,10.,100.,1000.]).view(2,1,1,2)
    result = m.pool(points.view(2,2,1,2,3),p,v)
    expected = torch.zeros((1,1,200,200))
    expected[0,0,1,0] = 1.+5.*100.
    expected[0,0,1,100] = (6.+8.)*1000.
    torch.testing.assert_close(result,expected)


def test_decode_concatenates_previous_before_current():
    c2 = torch.zeros(1).expand(6,256,64,176)
    fpn = torch.zeros(1).expand(6,256,16,44)
    state = SimpleNamespace(_check=lambda:None,device=torch.device('cpu'),
        lift=lambda features,calib,i:torch.full((1,1,1,1),float(i)),
        spatial=lambda x:x)
    views = [(c2,fpn),(c2,fpn),(c2,None)]
    ans = m.Stereo.decode(state,views,poses())
    assert ans.flatten().tolist()==[1.,0.]
    with pytest.raises(ValueError):
        m.Stereo.decode(state,views[::-1],poses())


def test_checkpoint_identity_rejected_before_deserialization(tmp_path,monkeypatch):
    bad = tmp_path/'incorrect.pth'
    bad.write_bytes(b'no valid checkpoint')
    monkeypatch.setattr(torch,'load',lambda *a,**k:pytest.fail('Should not deserialize'))
    with pytest.raises(ValueError,match='checkpoint'):
        m.Stereo(bad)


@pytest.mark.skipif(not CHECKPOINT.is_file(),reason='Local M2 weights required')
def test_frozen_checkpoint_is_complete():
    model = m.Stereo(CHECKPOINT)
    assert model.signature==dict(checkpoint=m.SHA256,epoch=23,updates=52776,tensors=562)
    assert len(model.state_dict())==562 and not model.training
    assert sum(p.numel() for p in model.parameters())==58668414
    assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.skipif(not os.environ.get('PRIOROCC_M2_ROOT') or not CHECKPOINT.is_file(),
                    reason='Set PRIOROCC_M2_ROOT to verify a v211 training window on CPU')
def test_archive_cold_and_cached_logits():
    from tools.eval import archive_v211 as cache
    table = cache.table.open_geometry('train')
    source = cache.table.images('train')
    ids = m.history_indices(table['scenes'],18)
    assert len(set(ids))==3 and m.CAMERAS==cache.table.windows.CAMERAS
    rows = [{'token':table['tokens'][i]} for i in ids]
    cameras = cache.table.reg.Raw(Path(os.environ['PRIOROCC_M2_ROOT']),SimpleNamespace(infos=rows))
    raw = [cameras.frame(item['token']) for item in rows]
    rgb = [source[i] for i in ids]
    model = m.Stereo(CHECKPOINT).eval()
    norm = cache.ref.ar.adapter.normalize_views(rgb[0][None].flip(-1),'cpu')
    torch.testing.assert_close(m.normalize(rgb[0],'cpu'),norm,rtol=0,atol=0)
    for clock in ('public','lidar'):
        pose = cache.ref.calibration(raw[0],clock,'cpu')[1]
        torch.testing.assert_close(m.geometry(raw,clock).sensor2key[0],pose,rtol=0,atol=1.e-6)
    out = model(rgb,raw)
    assert out.shape==(200,200,16,18) and torch.isfinite(out).all()
    assert out.argmax(-1).unique().numel()>=6
    cached = model.decode([model.encode(x) for x in rgb],raw)
    torch.testing.assert_close(out,cached,rtol=0,atol=0)
