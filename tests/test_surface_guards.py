from pathlib import Path
import runpy

import torch

PLUGIN = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin'
free_probes = runpy.run_path(str(PLUGIN / 'datasets/pipelines/surface_targets.py'))['free_probes']
guards = runpy.run_path(str(PLUGIN / 'models/model_utils/prior_supervision.py'))['surface_guards']


def test_ray_geometry_visibility_and_bda():
    grid = dict(x=[-5,5,1], y=[-1,1,2], z=[-1,1,2])
    labels = torch.full((10,1,1), 17)
    labels[3] = 4
    visible = torch.ones_like(labels)
    visible[4] = 0
    points = torch.tensor([[3.5,0,0], [.8,0,0]])
    bda = torch.diag(torch.tensor([-1.,1.,1.]))
    out = free_probes(points, torch.eye(4), bda, labels, visible, grid, (1.,2.,3.,4.))
    assert out.tolist() == [[2,-1,-1,-1], [-1]*4]
    assert free_probes(points[:0], torch.eye(4), bda, labels, visible, grid).shape == (0,3)


def test_only_confirmed_interior_and_free_voxels_receive_gradients():
    seg = torch.zeros(2,17,1,1)
    seg[0,11] = 7
    seg.requires_grad_()
    vol = torch.zeros(2,5,1,1,18)
    vol[:,[0,2,3,4],0,0,11] = 2
    vol[:,1,0,0,17] = 2
    vol.requires_grad_()
    gt = torch.tensor([11,11,11,17,17]).view(1,5,1,1).repeat(2,1,1,1)
    seen = torch.ones_like(gt)
    seen[:,4] = 0
    surf = torch.full((2,1,1,1), 11)
    idx = torch.zeros_like(surf)
    probes = torch.tensor([3,4,2,-1]).view(1,1,1,1,4).repeat(2,1,1,1,1)
    out = guards(seg, vol, gt, seen, surf, idx, probes, .05, .025)
    assert out['hole_support'] == out['free_support'] == 1
    (out['loss_hole'] + out['loss_free']).backward()
    assert seg.grad is None
    assert vol.grad.abs().sum(-1).reshape(2,5).nonzero().tolist() == [[0,1],[0,3]]
    assert vol.grad[0,1,0,0,11] < 0 and vol.grad[0,3,0,0,17] < 0
    for invalid in (13,17,255):
        gt[:,1] = invalid
        assert guards(seg, vol, gt, seen, surf, idx, None, 1., 0.)['loss_hole'] == 0
    gt[:,1] = 11
    seen[:,2] = 0
    assert guards(seg, vol, gt, seen, surf, idx, None, 1., 0.)['loss_hole'] == 0


def test_no_flattened_wrap_and_no_empty_target_nan():
    gt = torch.full((1,2,2,1), 11)
    pred = torch.zeros(*gt.shape,18, requires_grad=True)
    with torch.no_grad():
        pred[...,11] = 1
        pred[0,1,0,0,17] = 2
    seg = torch.zeros(1,17,1,1)
    seg[:,11] = 9
    for i in (1,-1):
        result = guards(seg, pred, gt, gt.bool(), torch.tensor([11]), torch.tensor([i]),
                        torch.tensor([[-1]]), .05, .025)
        (result['loss_hole']+result['loss_free']).backward()
        assert pred.grad.abs().sum() == 0


def test_report_uses_fixed_denominators_and_rejects_false_fills():
    import numpy as np
    import pytest
    check = runpy.run_path(str(PLUGIN.parents[1] / 'tools/eval/check_4d.py'))
    gt = np.array([11,11,11,17,17,11])[:,None,None]
    pred = np.array([11,17,11,11,17,17])[:,None,None]
    counts = check['surface_counts'](pred, gt, np.ones_like(gt))
    assert counts.tolist() == [1,1,1,2,1,3]
    base = dict(samples=4818, anchors='abc', forecast_history=True, params=3,
                surface_counts=counts, scores=np.zeros((4,17)))
    row = dict(base, surface_counts=[0,1,1,2,1,3], scores=np.ones((4,17)))
    assert check['guard_study'](base, row)
    row['surface_counts'][2] = 2
    assert not check['guard_study'](base, row)
    with pytest.raises(ValueError):
        check['guard_study'](base, dict(row, anchors='def'))


def test_pipeline_uses_selected_return_for_probes():
    """Exercise the actual pipeline class without importing the CUDA plugin."""
    import ast
    import numpy as np
    from types import SimpleNamespace
    path = PLUGIN / 'datasets/pipelines'
    cls = next(n for n in ast.parse((path / 'loading.py').read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'PointToMultiViewDepth')
    cls.decorator_list = []
    env = runpy.run_path(str(path / 'surface_targets.py'))
    env.update(np=np, Quaternion=lambda _: SimpleNamespace(rotation_matrix=np.eye(3)))
    exec(compile(ast.Module(body=[cls], type_ignores=[]), 'loading.py', 'exec'), env)
    grid = dict(x=[-1,1,2], y=[-1,1,2], z=[0,6,6], depth=[1.,6.,.5])
    transform = env['PointToMultiViewDepth'](grid, surface_stride=2, paired_surfaces=True,
                                             pixel_links=True)
    meta = dict(sensor2ego_translation=[0]*3, sensor2ego_rotation=None,
                ego2global_translation=[0]*3, ego2global_rotation=None)
    frame = dict(meta, lidar2ego_translation=[0]*3, lidar2ego_rotation=None, cams={'a':meta})
    eye = torch.eye(3)
    labels = torch.tensor([17,17,17,11,17,4]).view(1,1,6)
    for pts in ([[0.,0.,5.5],[0.,0.,3.5]], [[0.,0.,5.5],[0.,0.,1.5]], []):
        result = transform(dict(points=SimpleNamespace(tensor=torch.tensor(pts).reshape(-1,3)),
            curr=frame, cam_names=['a'], voxel_semantics=labels, mask_camera=torch.ones_like(labels),
            img_inputs=[torch.zeros(1,3,2,2), None, None, eye[None], eye[None], torch.zeros(1,3), eye]))
        if pts and pts[-1][2] == 3.5:
            assert result['gt_pixel_links'].dtype == torch.int32
            assert result['gt_pixel_links'].flatten().tolist() == [35, -1, -1, -1]
            assert result['gt_surface_index'].item() == 3
            assert result['gt_free_index'].flatten().tolist() == [2,1,0]
        else:
            assert (result['gt_pixel_links'] == -1).all()
            assert result['gt_surface_index'].item() == -1
            assert (result['gt_free_index'] == -1).all()
