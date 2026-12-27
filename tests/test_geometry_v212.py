"""CPU checks for the distinction between a pooling slab and a visibility label."""
import numpy as np
import pytest
import torch

from tools.eval import geometry_v212 as g, precision_v212 as precision
from tools.eval import neighbor_v212 as neighbor
from tools.eval import space_v211 as space
from tools.eval import priorocc_surface_pairs as surface, coverage_v197 as cov


def frame():
    world = np.tile(np.eye(4),(7,1,1))
    world[:,0,3] = 1432.+np.arange(7)*.012345
    static = np.tile(np.eye(4),(6,1,1))
    static[:,2,3] = 1.55
    k = np.tile(np.array([[850.,0.,802.],[0.,850.,461.],[0.,0.,1.]]),(6,1,1))
    return dict(world=world,K=k,static=static,s2e=np.linalg.inv(world[6]) @ world[:6] @ static)


def test_reference_exact_and_pose_cast_matters():
    raw = frame()
    for tag in ('public','lidar'):
        k, pose = g.ref.calibration(raw,tag,'cpu')
        points = g.ref.frustum(raw,tag,'cpu')
        assert torch.equal(points,precision.with_pose(k,pose))
    new = g.ref.calibration(raw,'public','cpu')[1]
    assert not torch.equal(new,precision.cast_last(raw))


def test_orthogonal_grid_controls():
    raw = frame()
    cells = {v.mode:v for v in g.grids(raw)}
    assert tuple(cells) == g.MODES
    for name in ('public','lidar','cell'):
        assert torch.equal(cells[name].xyz,g.ref.frustum(raw,name,'cpu'))
    torch.testing.assert_close(cells['aligned'].xyz,cells['lidar'].xyz,atol=1.e-4,rtol=1.e-5)
    for end, mid in [('lidar','end_mid'),('cell_edge','cell')]:
        a,b = cells[end],cells[mid]
        for d in (0,61,87):
            t = a.pose[:,None,None,:3,3]
            ratio = (1.25+.5*d)/(1.+.5*d)
            torch.testing.assert_close((a.xyz[:,d]-t)*ratio,b.xyz[:,d]-t,atol=1.e-5,rtol=1.e-5)
    assert not torch.allclose(cells['lidar'].xyz,cells['cell_edge'].xyz)


def test_long_slab_and_joint_lower_bounds_are_disjoint():
    points = torch.tensor([[-40.,-40.,-1.],[-40.3,0.,0.],[0.,-40.3,-2.],[0.,0.,-7.399],
                           [0.,0.,-7.401],[-40.401,0.,0.],[40.,0.,-2.],[0.,40.,0.],
                           [0.,0.,5.399],[1.,1.,5.41]])[None]
    pool = g.partition(points)
    assert np.flatnonzero(pool.strict).tolist() == [0,8]
    assert np.flatnonzero(pool.below).tolist() == [3]
    assert np.flatnonzero(pool.side).tolist() == [1]
    assert np.flatnonzero(pool.both).tolist() == [2]
    assert pool.truncate.sum() == 5
    changed = points.clone()
    changed[0,0,0] += .5
    report, peak = precision.drift(points,changed)
    assert report['public_switch'] == report['floor_switch'] == 1
    assert peak == .5


def test_slab_intersection_negative_parallel_and_outside():
    starts = np.array([[.2,.1,1.], [.1,.2,0.], [.4,.2,.5]])
    dirs = np.array([[0.,0.,-1.],[0.,0.,1.],[0.,0.,1.]])
    lo, hi = g.interval(starts,dirs,np.zeros_like(starts),np.full_like(starts,.4))
    assert np.allclose(lo[:2],[.6,0.]) and np.allclose(hi[:2],[1.,.4])
    assert lo[2] == np.inf and hi[2] == -np.inf


def test_below_floor_point_never_becomes_a_physical_label():
    gt = np.full(tuple(g.GRID),17,np.uint8)
    visible = np.ones_like(gt,bool)
    gt[100,100,0] = 11
    pose = torch.eye(4)[None]
    pose[0,2,3] = 1.46
    points = torch.zeros(1,88,3)
    # z=-0.54 is above the last visible voxel. The next public sample is z=-1.04.
    points[0,:,2] = 1.46-torch.arange(1.,45.,.5)
    geometry = g.Geometry('public',points,pose,1.,True)
    assert g.partition(points).below.any()
    assert g.first(geometry,points,gt,visible).cls[0] == -1
    gt[100,100,1] = 7
    visible[100,100,1] = False
    blocked = g.first(geometry,points,gt,visible)
    assert blocked.cls[0] == -2 and blocked.voxel[0] == -1


def test_first_hit_exactly_replays_original_voxel_rules():
    r = frame()
    generator = np.random.default_rng(19)
    gt = generator.integers(0,18,size=tuple(g.GRID),dtype=np.uint8)
    mask = generator.random(size=gt.shape) > .25
    geometry = next(g.grids(r))
    hit = g.first(geometry,g.flatten(geometry.xyz),gt,mask)
    d,c = surface.first_hit(geometry.xyz,torch.from_numpy(gt),torch.from_numpy(mask),cov.GRID)
    assert np.array_equal(hit.cls.clip(-1),c.numpy())
    active = hit.cls >= 0
    assert active.any()
    assert np.array_equal(hit.d[active],d.numpy()[active])
    assert np.array_equal(gt.ravel()[hit.voxel[active]],hit.cls[active])


def test_receiver_categories_are_exclusive_and_use_x_major_addresses():
    gt = np.full(tuple(g.GRID),17,np.uint8)
    mask = np.ones_like(gt,bool)
    mask[0,0,:] = False
    gt[2,3,2] = 11
    gt[2,4,2] = 7
    gt[3,4,:2] = [11,4]
    gt[4,4,1] = 15
    groups = g.destinations(gt,mask)
    assert sum(m.sum() for k,m in groups.items() if k != 'all') == 40000
    assert groups['no_visible'][0] and groups['ground_only'][403] and groups['dynamic_clear'][404]
    assert groups['dynamic_ground'][604] and groups['other'][804]


def test_feature_superposition_matches_public_scatter_when_points_collide():
    xyz = torch.full((6,88,16,44,3),55.)
    xyz[0,:3,0,0] = torch.tensor([[0.,0.,0.],[0.,0.,-2.],[0.,0.,-2.5]])
    xyz[1,:2,0,0] = torch.tensor([[-40.1,1.,0.],[-40.1,1.,-2.]])
    geom = g.Geometry('public',xyz,None,1.,True)
    pool = g.partition(g.flatten(xyz))
    p = torch.zeros(6,88,16,44)
    p[0,:3,0,0] = torch.tensor([.2,.4,.4])
    p[1,:2,0,0] = .5
    features = torch.ones(6,2,16,44)
    site = np.arange(40000) == 100*200+100
    score,err = g.feature_norm(geom,pool,p,features,dict(site=site))
    assert err < 1.e-6
    assert score['site']['full'] == pytest.approx(2.)
    assert score['site']['below'] == pytest.approx(1.28)
    assert score['site']['side'] == 0.


def test_coarse_and_endpoint_sensor_assignments_share_the_field_of_view():
    r = frame()
    r['K'] = np.tile(np.eye(3),(6,1,1))
    r['s2e'] = np.tile(np.eye(4),(6,1,1))
    # A pixel with x=12 and y=12 is in cell zero but nearest to endpoint one.
    xyz = np.array([[12./.44-.5,152./.44-.5,1.], [0.,0.,45.], [-500.,100.,2.]])
    result = g.sensor_return(r,xyz)
    assert np.flatnonzero(result['cell']).tolist() == (704*np.arange(6)).tolist()
    assert np.flatnonzero(result['end']).tolist() == (704*np.arange(6)+45).tolist()
    duplicated = np.concatenate((xyz,xyz[:1]*2),axis=0)
    depth,ids = neighbor.measure(duplicated,r)
    for key in ('end','cell'):
        assert np.array_equal(depth[key],result[key])
        assert (ids[key][depth[key]>0]==0).all()


def test_permutation_preserves_conditioned_sign_frequencies():
    codes = np.array([6,6,6,6,5,5,1])
    valid = np.array([True,True,True,False,True,True,False])
    left = np.array([False,True,True,True,False,True,False])
    p = neighbor.permutation(left,valid,codes)
    assert np.allclose(p,[2/3,2/3,2/3,0.,.5,.5,0.])


def test_same_cardinality_neighbor_controls_and_unknown_proxy():
    hit = g.Surface(cls=np.array([4,4,4,4,7]),d=np.array([4]*5),
                    voxel=np.arange(5),entry=np.array([2.9,3.1,2.8,3.1,3.1]),
                    exit=np.array([3.2,3.6,3.6,3.4,3.6]))
    measured = np.array([2.65,3.65,2.65,3.1,2.65])
    tags = np.array([4,-1,4,4,7])
    stats = neighbor.neighboring(hit,measured,tags,np.arange(5))
    cars = stats['car']
    assert cars['singleton'] == 2 and cars['picked'] == 2 and cars['reversed'] == 0
    assert cars['always_left'] == cars['always_right'] == cars['permuted'] == 1
    assert cars['picked_same'] == 1 and cars['picked_voxel'] == 2
    assert stats['pedestrian']['picked'] == 0 and stats['pedestrian']['reversed'] == 1


def test_all_v211_axis_interventions_match_the_partition():
    raw = frame()
    for tag in ('public','lidar'):
        k, rt = g.ref.calibration(raw,tag,'cpu')
        xyz = space.frustum(k[None],rt[None])
        assert torch.equal(xyz,g.ref.frustum(raw,tag,'cpu'))
        # Cover all four categories even for this deliberately artificial calibration.
        xyz[0,:4,0,0] = torch.tensor([[3.,8.,0.],[-40.1,8.,0.],[3.,8.,-3.],[-40.1,8.,-3.]])
        pool = g.partition(g.flatten(xyz))
        for fx,fz in ((0,0),(0,1),(1,0),(1,1)):
            data = space.locations(xyz,floor_xy=fx,floor_z=fz)
            mask = (pool.strict | (pool.below & (not fz)) | (pool.side & (not fx)) |
                    (pool.both & (not fx) & (not fz)))
            keep = torch.from_numpy(mask).reshape(6,16,44,88).movedim(3,1).flatten()
            assert torch.equal(keep.nonzero().flatten(),data.depth)
            z = data.depth//704 % 88
            xmajor = torch.from_numpy(pool.index)[data.ray,z]
            assert torch.equal(data.column,(xmajor % 200)*200+xmajor//200)
