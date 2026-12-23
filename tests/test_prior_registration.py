"""Spatial alignment and shared calibrated semantic probabilities before lift."""
import ast
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'projects/mmdet3d_plugin/models'
ray = SimpleNamespace(**runpy.run_path(str(MODELS / 'model_utils/ray_coupling.py')))


def displaced_views():
    rng = torch.Generator().manual_seed(71)
    fg = torch.randint(2, (9, 13, 19), generator=rng).float()
    p = torch.stack((fg, 1-fg), dim=1)
    q = torch.zeros(9, 17, 13, 19)
    q[:, 4], q[:, 11] = fg, 1-fg
    pad = F.pad(q, (1, 1, 1, 1), mode='replicate')
    observed = torch.stack([pad[i, :, 2-i//3:15-i//3, 2-i%3:21-i%3] for i in range(9)])
    return p, q, observed


def test_unknown_offsets_not_supplied_to_estimator_and_no_cross_view_mixing():
    depth, expected, q = displaced_views()
    lag = ray.semantic_lag(depth, q)
    assert lag.argmax(1).tolist() == list(range(9))
    align = ray.register_semantics(depth, q, 'align')
    assert align.min() >= 0
    torch.testing.assert_close(align[..., 1:-1, 1:-1], expected[..., 1:-1, 1:-1], atol=1e-5, rtol=1e-5)
    value = ray.register_semantics(depth, q)
    torch.testing.assert_close(value, ray.register_semantics(depth, align, 'sharpen'))
    single = torch.cat([ray.register_semantics(p[None], s[None]) for p, s in zip(depth, q)])
    torch.testing.assert_close(value, single)
    torch.testing.assert_close(ray.register_semantics(depth.flip(-1), q.flip(-1)).flip(-1), value)


def test_sparse_evidence_and_constant_inputs_cannot_manufacture_alignment():
    p, _, q = displaced_views()
    constant = torch.ones_like(p) / 2
    assert ray.semantic_lag(constant, q).argmax(1).eq(4).all()
    torch.testing.assert_close(ray.register_semantics(constant, q, 'align'), q)
    uniform = torch.full_like(q, 1./17)
    torch.testing.assert_close(ray.register_semantics(p, uniform), uniform)
    assert ray.semantic_lag(p[..., :2], q[..., :2]).argmax(1).eq(4).all()
    with pytest.raises(ValueError, match='mode'):
        ray.register_semantics(p, q, 'unknown')


@pytest.mark.parametrize('mode', ['register', 'regional', 'spatial', 'adaptive', 'align', 'sharpen'])
def test_signed_contrast_never_erases_soft_labels_or_their_gradients(mode):
    torch.manual_seed(51)
    p = torch.randn(2, 11, 7, 8, requires_grad=True)
    seg = torch.randn(2, 17, 7, 8, requires_grad=True)
    prob = ray.register_semantics(p.softmax(1), seg.softmax(1), mode)
    torch.testing.assert_close(prob.sum(1), torch.ones_like(prob[:, 0]))
    assert prob.min() > 0
    (-prob[:, 7].log().mean()).backward()
    assert torch.isfinite(seg.grad).all() and seg.grad.abs().sum() > 0
    assert p.grad is None


@pytest.mark.parametrize('mode', ['register', 'regional', 'adaptive'])
def test_real_lift_uses_the_same_prior_in_height_pool_and_supervision(monkeypatch, mode):
    # Extract the real forward method to avoid importing the CUDA extensions.
    path = MODELS / 'necks/view_transformer.py'
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == 'LSSViewTransformerBEVDepth')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'forward')
    monkeypatch.setitem(sys.modules, '_registration.models.model_utils.ray_coupling', ray)
    env = dict(torch=torch, __package__='_registration.models.necks')
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), env)
    p, _, observed = displaced_views()
    x = torch.ones(1, 9, 1, 13, 19)
    logits = observed.clamp_min(.001).log().requires_grad_()
    def depth_net(image, *args, sem_logits):
        assert sem_logits is logits
        return torch.cat((p.clamp_min(.001).log(), image), 1), None
    def project(view, depth, features, static, *args):
        torch.testing.assert_close(features[:, 1:], static)
        return features, depth, None, ray.subcell_split(depth, static)[0]
    vt = SimpleNamespace(D=2, height_strength=.5, order_from_prior=True, subcell=True,
                         depth_net=depth_net, out_channels=1, view_transform_core=project)
    def forward(**kw):
        return env['forward'](vt, [x]+[None]*7, sem_logits=logits, pool_semantics=True, **kw)
    old = forward()
    assert len(old) == 4
    feat, depth, _, assignment, prior = forward(prior_registration=mode)
    assert not torch.allclose(feat, old[0])
    torch.testing.assert_close(prior, ray.register_semantics(depth, logits.softmax(1), mode))
    torch.testing.assert_close(assignment, ray.subcell_split(depth, prior)[0])
    (feat[:, 5].sum()+assignment.tilt.square().mean()).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0


def test_regional_consensus_recovers_opposing_offsets_away_from_the_seam():
    fg = torch.randint(2, (1, 16, 48), generator=torch.Generator().manual_seed(49)).float()
    p = torch.stack((fg, 1-fg), dim=1)
    q = torch.zeros(1, 17, 16, 48)
    q[:, 7], q[:, 15] = p[:, 0], p[:, 1]
    pad = F.pad(q, (1, 1, 0, 0), mode='replicate')
    obs = torch.cat((pad[..., :24], pad[..., 26:]), -1)
    lag = ray.semantic_lag(p, obs, regional=True)
    assert lag.shape == (1, 9, 16, 48)
    torch.testing.assert_close(lag.sum(1), torch.ones_like(fg))
    peak = lag.argmax(1)
    assert (peak[..., :12] == 5).all() and (peak[..., -12:] == 3).all()
    out = ray.register_semantics(p, obs, 'regional')
    torch.testing.assert_close(out.sum(1), torch.ones_like(fg))
    assert (out - q).abs().sum() < (obs - q).abs().sum()
    torch.testing.assert_close(ray.register_semantics(p[..., :1], q[..., :1], 'regional'),
                               ray.register_semantics(p[..., :1], q[..., :1], 'sharpen'))


def test_restoration_responds_to_class_uncertainty_per_camera():
    p, q, _ = displaced_views()
    clean = q[:1]
    diffuse = clean * .15 + .85/17
    batch = torch.cat((clean, diffuse))
    depth = p[:1].expand(2, -1, -1, -1)
    out = ray.register_semantics(depth, batch, 'adaptive')
    torch.testing.assert_close(out[:1], ray.register_semantics(p[:1], clean, 'spatial'))
    torch.testing.assert_close(out[1:], ray.register_semantics(p[:1], diffuse, 'regional'))
    assert not torch.allclose(out[1:], diffuse)


def test_static_temporal_control_with_identical_history():
    script = ROOT / 'tools/eval/probe_registration_history.py'
    probe = SimpleNamespace(**runpy.run_path(str(script)))
    matcher = probe.Temporal([.5, 1., 1.5, 2.], .4).eval()
    a, b = probe.probe(61, matcher, ['adaptive'], ['clean', 'jitter'])
    assert a['history_delta_m'] == a['proposal_delta_m'] == 0.
    assert a['support'] == a['reference_support'] > 0
    assert b['history_delta_m'] > 0 and b['reference_support'] == a['support']
