import numpy as np
import pytest
import torch

from tools.eval import audit_ground_elevation as el
from tools.eval import audit_depth_observations as laser
from tools.eval import audit_surface_proxy as audit
from tools.eval import physical_surface as f
from tools.eval import run_v95

b = audit.b


def test_projection_only_no_wrapping_and_occlusion_priority():
    gt = torch.tensor([[[11,13,4,17,17,14],[14,17,255,17,17,17],[17,13,17,17,17,17]]])
    mask = gt!=17
    mask[0,0,1] = False
    mask[0,0,2] = False
    before = gt.clone(),mask.clone()
    y,m = f.proxy(gt,mask)
    assert y.tolist()==[[[17,17,4,13,17,17],[17,17,255,17,17,17],[17,17,17,13,17,17]]]
    assert not m[0,0].any() and m[0,2,3]
    assert torch.equal(gt,before[0]) and torch.equal(mask,before[1])
    y2,m2 = f.proxy(gt,mask,rigid=True)
    assert y2[0,0].tolist()==[17,17,11,13,4,17]
    assert m2[0,0].tolist()==[False,False,True,False,False,False]
    batched = f.proxy(torch.stack((gt,gt)),torch.stack((mask,mask)))
    assert all(torch.equal(x[0],v) and torch.equal(x[1],v) for x,v in zip(batched,(y,m)))
    with pytest.raises(ValueError):
        f.proxy(gt,mask,levels=0)
    with pytest.raises(ValueError):
        f.proxy(gt,mask.long())


def test_unchanged_3d_targets_and_two_separate_loss_controls():
    grid = dict(x=(0.,2.,1.),y=(0.,2.,1.),z=(-1.,1.,.4))
    gt = torch.full((2,2,5),17,dtype=torch.uint8)
    gt[0,0,0] = 11
    gt[1,0,1] = 7
    mask = gt<17
    pts = torch.tensor([[[[[.2,.2,0.],[1.2,.2,0.]]],
                         [[[.2,.2,-.4],[1.2,.2,-.4]]],
                         [[[.2,.2,-.8],[1.2,.2,-.8]]]]])
    for mode in f.MODES:
        for kind,enabled in [('mass',f.MASS),('surface',f.SURFACE)]:
            y,m = f.targets(mode,gt,mask,kind=kind)
            d,c = b.surface.first_hit(pts,y,m,grid)
            assert d[0]==(0 if mode in enabled else 2) and c[0]==11
            assert c[1]==(-1 if mode=='global' else 7)
    assert gt[0,0,0]==11 and gt[0,0,2]==17 and mask.sum()==2


def test_physical_surface_has_identical_inference_and_no_teacher():
    from tools.eval import bench_live_prior,bench_priorocc_window
    init = torch.zeros(152,256,1,1),torch.zeros(152)
    torch.manual_seed(42)
    reference = b.RealV7BenchModel('Real_v96_both',*init)
    for variant in b.PROXY_STUDENTS:
        torch.manual_seed(42)
        model = b.RealV7BenchModel(variant,*init)
        assert not model.requires_prior and model.net.split_route=='both'
        assert variant not in b.CITY_TRAIN and variant in b.SURFACE_STUDENTS
        torch.testing.assert_close(reference.state_dict(),model.state_dict(),rtol=0,atol=0)
        bench_live_prior.check_mode(variant,'rgb',False)
        with pytest.raises(ValueError):
            bench_live_prior.check_mode(variant,'online',True)
        assert bench_priorocc_window.semantic_protocol(variant)['model_input']=='rgb'
    assert tuple(run_v95.GROUPS['v112']) == b.PROXY_STUDENTS
    jobs = dict(run_v95.stages('v112'))
    assert 'v112_plain' in str(jobs['classes'][1])
    assert not any('teacher' in str(k) for k in jobs['train'][1:])


def test_front_and_joint_inputs_have_independent_masks_and_pair_labels():
    grid = dict(x=(0.,2.,1.),y=(0.,2.,1.),z=(-1.,1.,.4))
    gt = torch.full((1,2,2,5),17,dtype=torch.uint8)
    gt[0,0,0,0] = 11
    gt[0,0,1,1] = 7
    mask = gt<17
    pts = torch.rand(2,4,4,4,3)
    pts[...,2] = torch.tensor([.4,0.,-.4,-.8])[None,:,None,None]
    origin = b.surface.surface_targets(pts,gt,mask,grid)
    for mode in f.MODES:
        q,pairs,support,target,visible = f.supervision(mode,pts,gt,mask,grid,*origin)
        front = b.surface.surface_targets(pts,*f.targets(mode,gt,mask,kind='surface'),grid)
        y,m = f.targets(mode,gt,mask,kind='mass')
        torch.testing.assert_close((q,pairs),front)
        torch.testing.assert_close((target,visible),(y,m))
        torch.testing.assert_close(support,b.surface.surface_targets(pts,y,m,grid)[0])


def test_analytic_points_distinguish_floor_offset_and_pure_columns():
    gt = np.full((200,200,16),17,np.uint8)
    gt[120,100,0] = 11
    gt[121,100,2] = 7
    gt[122,100,2] = 7
    gt[122,100,0] = 11
    xyz = np.array([[8.1,.1,0.],[8.5,.1,.01],[8.9,.1,.01]])
    c,residual,height,scores = el.locations(xyz,gt,gt<17)
    assert c.tolist()==[11,7]
    np.testing.assert_allclose(residual,[.8,.01])
    assert scores[:,1].tolist()==[False,True] and scores[:,3].tolist()==[True,False]


def test_minimum_depth_and_nearest_center_differ_in_the_same_quadrant():
    values = np.array([[0,0,0,0,0],[4,1,4,12,12],[4,1,12,4,12],[10,5,20,30,40]])
    low,center = laser.summarize(*values)
    np.testing.assert_equal(low[:,0],[5,20,30,40])
    np.testing.assert_equal(center[:,0],[10,20,30,40])
    ref = np.zeros(4224)
    ref[0] = 5
    laser.validate_nearest(low,ref)
    with pytest.raises(ValueError):
        laser.validate_nearest(low,ref+1)
    q = torch.zeros(1,19,2,2)
    for i,c in enumerate((0,1,11,13)):
        q[0,c,i%2,i//2] = 1.
    assert audit.mapped(q).flatten().tolist()==[11,13,7,4]
