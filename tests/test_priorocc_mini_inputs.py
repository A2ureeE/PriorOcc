import math
import numpy as np
import torch
from tools.eval import audit_priorocc_mini_inputs as audit


def test_camera_time_pose_in_lidar_frame():
    h = math.sqrt(.5)
    lid = dict(translation=[1e6, 2e6, 0], rotation=[h, 0, 0, h])
    cam = dict(translation=[1e6, 2e6 + .02, 0], rotation=[1, 0, 0, 0])
    mapped = audit.relative_pose(lid, cam) @ np.array([1., 0., 0., 1.])
    np.testing.assert_allclose(mapped, [.02, -1., 0., 1.], atol=1e-7)


def test_drop_legacy_ids_preserves_empty_cells_and_source():
    q = torch.zeros(2, 3, 17, 1, 3, dtype=torch.float16)
    q[:, :, 8, :, 0] = 1.
    q[:, :, [9, 11], :, 1] = .5
    original = q.clone()
    cleaned = audit.drop_unmapped(q)
    assert torch.equal(q, original)
    assert cleaned[..., 0].count_nonzero() == cleaned[..., 2].count_nonzero() == 0
    assert (cleaned[:, :, 11, :, 1] == 1).all()
    assert cleaned[:, :, [8, 9]].count_nonzero() == 0


def test_voxel_to_pixel_probe_respects_centers_and_excludes_behind_camera():
    from tools.eval.probe_priorocc_v7_labels import project
    xyz = torch.tensor([[100, 100, 3], [100, 100, 0]])
    k = torch.tensor([[[2., 0., 16.], [0., 2., 16.], [0., 0., 1.]]])
    fine = torch.zeros(1, 32, 32, dtype=torch.uint8)
    fine[0, 17, 17] = 7
    q = torch.zeros(1, 17, 2, 2)
    q[0, 10, 1, 1] = 1.
    coarse, pixel = project(xyz, torch.eye(4)[None], k, q, fine)
    assert coarse.tolist() == [10, 255]
    assert pixel.tolist() == [7, 255]
