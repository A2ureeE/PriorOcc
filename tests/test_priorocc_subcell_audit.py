"""Independent checks at camera, supervision, actual lift and metric boundaries."""
import numpy as np
import pytest
import torch

from tools.eval import audit_priorocc_v7 as audit
from tools.eval import bench_priorocc_window as window
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import predict_priorocc_v8 as predict
from tools.eval.verify_subcell_audit import count_targets


def test_projected_surface_rays_hit_the_stride8_pixel_centres(monkeypatch):
    """Invert the whole camera transform, independently of subcell tensor order."""
    n, d, h, w = 2, 5, 3, 5
    for field, val in (('D_BINS', d), ('FH', h), ('FW', w)):
        monkeypatch.setattr(b, field, val)
    intrinsic = torch.tensor([[[70., 0., 31.], [0., 63., 12.], [0., 0., 1.]],
                              [[51., 0., 29.], [0., 57., 17.], [0., 0., 1.]]])
    pose = torch.eye(4).repeat(n, 1, 1)
    pose[1, :3, :3] = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    pose[:, :3, 3] = torch.tensor([[.3, -.2, 1.3], [1.7, -.9, .8]])
    rays = []

    def collect(x, *_):
        rays.append(x)
        return torch.zeros(1), torch.zeros(1)

    monkeypatch.setattr(b.surface, 'first_hit', collect)
    b.surface.quadrant_hits(b.make_frustum_ego(pose, intrinsic, 'cpu'), None, None, None)
    for ray, (dx, dy) in zip(rays, ((0, 0), (0, 1), (1, 0), (1, 1))):
        cam = torch.einsum('nij,ndhwi->ndhwj', pose[:, :3, :3],
                           ray - pose[:, None, None, None, :3, 3])
        pixel = torch.einsum('nij,ndhwj->ndhwi', intrinsic, cam)
        uv = pixel[..., :2] / pixel[..., 2:]
        expected_u = (torch.arange(w) * 16 + 3.5 + 8 * dx).expand(n, d, h, w)
        expected_v = (torch.arange(h) * 16 + 3.5 + 8 * dy).view(h, 1).expand(n, d, h, w)
        expected_z = (torch.arange(d) * .5 + 1.25).view(d, 1, 1).expand(n, d, h, w)
        torch.testing.assert_close(uv[..., 0], expected_u, atol=3e-5, rtol=0)
        torch.testing.assert_close(uv[..., 1], expected_v, atol=3e-5, rtol=0)
        torch.testing.assert_close(pixel[..., 2], expected_z)


def test_teacher_mixture_and_depth_ties_match_independent_losses_and_gradients():
    """Rebuild the scalar objective by camera, local offset and depth."""
    torch.manual_seed(101)
    n, h, w = 3, 2, 3
    classes = torch.randn(n, 4, 17, h, w, requires_grad=True)
    ownership = torch.randn(n, 4, 3, h, w, requires_grad=True)
    counts = torch.randint(0, 3, (n, 17, h * 2, w * 2), dtype=torch.uint8)
    counts[0, :, :, 0] = 0
    counts[0, 8:10, :, 0] = 10
    depths = torch.randint(3, (4, n * h * w))
    labels = torch.randint(-3, 17, depths.shape).clamp_min(-1)
    labels[:, 0] = torch.tensor([8, 9, -1, 3])  # GT old IDs still valid.
    depths[:, 0] = torch.tensor([1, 1, 0, 2])
    labels[:, 1] = torch.tensor([-1, 7, -1, -1])  # Unidentifiable depth.
    labels[:, 2] = -1
    teacher = counts.float().requires_grad_()
    actual = b.subcell.supervision(classes, ownership, (depths, labels), teacher)
    sem, depth = [], []
    for p in range(n * h * w):
        cam, offset = divmod(p, h * w)
        y, x = divmod(offset, w)
        for k in range(4):
            label = int(labels[k, p])
            q = counts[cam, :, 2 * y + k % 2, 2 * x + k // 2].float()
            q[8:10] = 0
            if q.sum():
                q /= q.sum()
            if label >= 0:
                q = q[label] * q
                q[label] += 1.
                if (labels[:, p] >= 0).sum() >= 2:
                    depth.append(-ownership[cam, :, depths[k, p], y, x].log_softmax(0)[k])
            if q.sum():
                sem.append(-(q / q.sum() * classes[cam, k, :, y, x].log_softmax(0)).sum())
    expected = torch.stack(sem).mean(), torch.stack(depth).mean()
    torch.testing.assert_close(actual, expected)
    variables = (classes, ownership)
    cs, ds, ts = torch.autograd.grad(sum(actual), (*variables, teacher), allow_unused=True)
    assert ts is None
    torch.testing.assert_close((cs, ds), torch.autograd.grad(sum(expected), variables))
    assert ds[0, :, :, 0, 1:].count_nonzero() == 0
    assert cs[0, 0, 8, 0, 0] < 0 and cs[0, 1, 9, 0, 0] < 0


def test_signal_counter_distinguishes_pairs_from_uninformative_assignment():
    n = 6 * 16 * 44
    d = torch.zeros(4, n, dtype=torch.long)
    y = torch.full_like(d, -1)
    y[:, 0] = 7
    y[:2, 1] = 4
    y[:2, 2] = torch.tensor([7, 4])
    d[1, 1:3] = 1
    counts = torch.zeros(6, 17, 32, 88, dtype=torch.uint8)
    counts[0, [4, 7], :2, :2] = 32
    counts[0, 8, 3, 3] = 64
    counts[0, 7, 4, 4] = 1
    data = count_targets(counts, (d, y))
    assert (data['assigned_cells'], data['assigned_all_same_class_cells'],
            data['assigned_all_same_depth_cells'], data['paired_cells'], data['pairs']) == (3, 2, 1, 1, 1)
    assert data['teacher_only'] == data['teacher_only_one_or_two_pixels'] == 1
    assert data['surface_changed'] == 4
    assert data['surface_tv_sum'] == pytest.approx(4 / 6)


@pytest.mark.parametrize('probe', ['clean', 'zero_match', 'reverse_match'])
def test_actual_live_mass_and_pair_odds_equal_explicit_dense_joint(monkeypatch, probe):
    """Exercise the full rank-2 + rank-3 conditional and the actual pruning mask."""
    monkeypatch.setattr(b, 'GRID_CFG', dict(x=(-4., 4., 1.), y=(-4., 4., 1.), z=(-1., 5.4, .4)))
    torch.manual_seed(104)
    n, d, h, w = 4, 88, 2, 3
    model = b.RealV7BenchModel('Real_v101_assign', torch.randn(152, 256, 1, 1) * .025, torch.zeros(152))
    torch.nn.init.normal_(model.subcell.depth.weight, std=.18)
    torch.nn.init.normal_(model.lifter.v_head.weight, std=.1)
    model.subcell_probe = probe
    observed = []

    def capture(q, p, pix, *_):
        observed.append((q, p, pix))
        return q

    model.live_transform = capture
    maps = torch.randn(n, 256, h, w), torch.randn(n, 256, h * 2, w * 2), torch.randn(n, 512, h, w)
    xyz = torch.rand(n, d, h, w, 3) * 3
    xyz[1, ::2, :, :, 1] = -5.
    _, dp, aux, _ = model.forward_frame(maps, None, xyz, batch_size=2, return_aux=True)
    raw = model.depth_conv(maps[0])
    ctx = raw[:, d:]
    p = model.lifter.s_vis(ctx).softmax(1)
    left = model.lifter.u_head(ctx).tanh().view(n, 2, d, h, w)
    right = model.lifter.v_head(ctx).tanh().view(n, 2, 17, h, w)
    base = torch.einsum('nrdhw,nrchw->ndhwc', left, right)
    prior, strength = aux['subcell']
    q = prior.softmax(2).mean(1)
    a = (q * p).sqrt().sum(1, keepdim=True)
    anchor = ((p + a * q) / (1 + a)).permute(0, 2, 3, 1)
    if probe == 'reverse_match':
        prior = prior.flip(1)
    residual = torch.einsum('nqdhw,nqchw->ndhwc', strength.softmax(1) - .25, prior)
    energy = base if probe == 'zero_match' else base + residual
    log_conditional = (anchor[:, None].log() + model.lifter.j_scale * energy).log_softmax(-1)
    shift = (base * p.permute(0, 2, 3, 1)[:, None]).sum(-1)
    depth = (raw[:, :d] + model.lifter.scale_d * shift).softmax(1)
    torch.testing.assert_close(dp, depth)
    joint = log_conditional.exp() * depth[..., None]
    torch.testing.assert_close(joint.sum(-1), dp)
    keep = dp > 1. / d
    keep.scatter_(1, dp.argmax(1, keepdim=True), True)
    keep &= xyz[..., 1] >= -4.
    (conditional, mass, pix), = observed
    torch.testing.assert_close(mass[:, None] * conditional, joint[keep])
    c, _, y, x = keep.nonzero(as_tuple=True)
    torch.testing.assert_close(pix, (c * h + y) * w + x)
    # Distinct cameras and classes, both near→far and far→near.
    pairs = torch.tensor([[1, 0, 18, 7, 4], [6, 87, 23, 3, 4], [19, 61, 31, 4, 11]])
    _, _, u, v, lifter = aux['joint']
    margin = b.surface.pair_margin(u, v, lifter, pairs, d, h * w)
    odds = []
    for cell, da, db, ca, cb in pairs.tolist():
        cam, hw = divmod(cell, h * w)
        r = log_conditional[cam, :, hw // w, hw % w]
        odds.append(r[da, ca] + r[db, cb] - r[da, cb] - r[db, ca])
    torch.testing.assert_close(margin, torch.stack(odds), atol=2.e-6, rtol=1.e-5)


@pytest.mark.parametrize('variant', b.SCALE_STUDENTS)
def test_teacher_is_detached_from_window_input_and_inference(variant, tmp_path):
    assert predict.student_settings(tmp_path / (variant + '_0.pth')) == (variant, True)
    model = b.RealV7BenchModel(variant, torch.zeros(152, 256, 1, 1), torch.zeros(152))
    teacher = {i: torch.full((6, 17, 32, 88), i, dtype=torch.uint8) for i in (1, 3)}
    cache = dict(feats=None, scales=None, segs=None, subcell_labels=teacher)
    window.prepare_cache(cache, variant)
    assert not set(cache).intersection(('feats', 'segs', 'scales'))
    assert window.semantic_batch(model, cache, [3, 1], -1, 'cpu') == (None, None, (), 0)
    prior, aux, _, transferred = window.semantic_batch(model, cache, [3, 1], 0, 'cpu')
    assert prior is None and not model.requires_prior
    if variant in b.SCALE_TEACHER:
        torch.testing.assert_close(aux, torch.cat((teacher[3], teacher[1])))
        assert transferred == 12 * 17 * 32 * 88
    else:
        assert aux is None and not cache and transferred == 0
    with pytest.raises(ValueError, match='Single-frame student'):
        model.forward_frame(None, teacher[1], None)


def test_fixed17_metric_does_not_reward_a_missing_class():
    # As on mini fold 5, class 5 is absent. One error predicts it instead
    # of another wrong class on a free voxel. The denominator must stay 17.
    cm = np.eye(18, dtype=np.int64) * 50
    cm[5, 5] = 0
    cm[17, 4] = 1
    altered = cm.copy()
    altered[17, 4], altered[17, 5] = 0, 1
    a, c = audit.summary(cm), audit.summary(altered)
    assert a['classes'] == 16 and c['classes'] == 17
    assert a['miou17'] == pytest.approx(100 * (15 + 50 / 51) / 17)
    assert c['miou17'] == pytest.approx(100 * 16 / 17)
    assert c['miou17'] > a['miou17'] and a['geo'] == c['geo']


def test_depth_invariant_ownership_flips_predictions_with_zero_pair_information():
    """A zero_match or reverse_match gap alone cannot establish depth matching.

    The preferred quadrant never varies with depth. Haar still produces
    a nonzero class bias, which changes even the depth-averaged MAP label.
    """
    logits = torch.zeros(1, 4, 17, 1, 1)
    logits[0, 0, 7] = logits[0, 3, 4] = 5.
    ownership = torch.zeros(1, 4, 3, 1, 1)
    ownership[:, 0] = 5.
    u, v = b.subcell.factors(logits, ownership)
    _, reversed_v = b.subcell.factors(logits.flip(1), ownership)
    prior = torch.zeros(17)
    prior[4] = .1
    depth = torch.tensor([.125, .375, .5])
    averaged = (depth @ u).expand_as(u)

    def prediction(left, right):
        conditional = (prior + left @ right[0]).softmax(-1)
        return int((depth @ conditional).argmax())

    assert prediction(u, v) == 7
    assert prediction(u * 0, v) == prediction(u, reversed_v) == 4
    assert prediction(averaged, v) == 7
    assert prediction(u - averaged, v) == 4
    pairs = torch.tensor([[0, 0, 1, 7, 4], [0, 2, 1, 4, 7]])
    assert not b.surface.assignment_margin(u, v, 1., pairs, 3, 1).any()
    assert not b.surface.assignment_margin(u, reversed_v, 1., pairs, 3, 1).any()
