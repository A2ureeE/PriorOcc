import numpy as np
import pytest
import torch

pytest.importorskip('triton')
from tools.eval import audit_history_cdf as audit
from tools.eval.history_visibility import visibility

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA visibility kernel')


def calibration():
    extrinsics = np.tile(np.eye(4), (6, 1, 1))
    intrinsics = np.tile(np.array([[271., 0., 353.3], [0., 246., 125.7], [0., 0., 1.]]), (6, 1, 1))
    for i in range(6):
        angle = i * np.pi / 3. + .117
        c, s = np.cos(angle), np.sin(angle)
        extrinsics[i, :3, :3] = [[s, 0., c], [-c, 0., s], [0., -1., 0.]]
        extrinsics[i, :3, 3] = [1.2 + .51 * c, .42 * s, 1.54 + i * .013]
    return torch.tensor(extrinsics).float(), torch.tensor(intrinsics).float()


def reference(ids, dp, s2e, K, points):
    indices = np.stack(np.unravel_index(ids, (200, 200, 16)), 1)
    xyz = audit.motion.ORIGIN + (indices + .5) * audit.motion.STEP
    voxel, ray, d = audit.project(xyz, s2e.numpy(), K.numpy())
    count = np.bincount(voxel, minlength=len(ids))
    assert (count > 1).any() and (count == 0).any()
    p = dp.cpu().permute(0, 2, 3, 1).reshape(-1, 88)[ray]
    xyz_ray = points.cpu().reshape(6, 88, 704, 3)[ray // 704, d, ray % 704]
    inside = ((xyz_ray >= torch.tensor([-40., -40., -1.])) &
              (xyz_ray < torch.tensor([40., 40., 5.4]))).all(1)
    # The two free channels in the audit are independent of class scores.
    terms, _ = audit.ray_terms(p, torch.zeros((*p.shape, 2)), torch.from_numpy(d), inside)
    values = terms[:, 0, [audit.METHODS.index('free'), audit.METHODS.index('kept_free')]]
    summed = np.zeros((len(ids), 2))
    np.add.at(summed, voxel, values.numpy())
    return summed / np.maximum(count[:, None], 1)


def test_dense_visibility_matches_audit_for_10000_voxels_with_overlapping_cameras():
    s2e, K = calibration()
    rng = torch.Generator(device='cuda').manual_seed(43)
    dp = torch.randn((6, 88, 16, 44), generator=rng, device='cuda').softmax(1)
    points = audit.bench.make_frustum_ego(s2e, K, 'cuda')
    ids = np.random.default_rng(17).choice(640000, 10000, replace=False)
    expected = reference(ids, dp, s2e, K, points)
    for ext, intr in [(s2e, K), (s2e.cuda(), K.cuda())]:
        dense = visibility(dp, ext, intr, points)
        assert dense.is_cuda and dense.is_contiguous() and dense.dtype == torch.float32
        assert dense.shape == (200, 200, 16, 2)
        actual = dense.view(-1, 2)[torch.as_tensor(ids, device=dp.device)].cpu().numpy()
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-6)


def test_depth_and_pixel_edges_and_clipped_center_ray():
    # Voxel [102,102,7] is exactly [1,1,2]. Its projected coordinates
    # (15.5,31.5) start cell (1,2). Camera Z=2 starts bin 2.
    s2e = torch.eye(4).repeat(6, 1, 1)
    s2e[:, :2, 3] = 1.
    K = torch.tensor([[250., 0., 15.5], [0., 250., 31.5], [0., 0., 1.]]).repeat(6, 1, 1)
    K[0, 0, 0] = .1  # Only the central ray in this view lands outside the grid.
    dp = torch.zeros((6, 88, 16, 44), device='cuda')
    dp[:, 0] = 1.
    dp[:, 0, 2, 1] = 0.
    dp[:, 1, 2, 1], dp[:, 2, 2, 1], dp[:, 3, 2, 1] = .1, .2, .7
    points = audit.bench.make_frustum_ego(s2e, K, 'cuda')
    assert points[0, 2, 2, 1, 0] >= 40.
    dense = visibility(dp, s2e, K, points)
    torch.testing.assert_close(dense[102, 102, 7].cpu(), torch.tensor([.7, .7 * 5 / 6]))


def test_no_view_is_neutral_even_for_large_tail_probability():
    s2e = torch.eye(4).repeat(6, 1, 1)
    s2e[:, 2, 3] = 10.  # All voxels behind all cameras
    _, K = calibration()
    dp = torch.zeros((6, 88, 16, 44), device='cuda')
    dp[:, -1] = 1.
    points = audit.bench.make_frustum_ego(s2e, K, 'cuda')
    assert torch.count_nonzero(visibility(dp, s2e, K, points)) == 0
