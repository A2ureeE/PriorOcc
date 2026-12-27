"""Contract checks for the train-only regional teacher."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from tools.eval import fine_v201, protocol_v205 as spec

region = spec.region


def test_teacher_partition_matches_native_information_probe():
    assert region.GROUPS == fine_v201.GROUPS
    assert sorted(c for group in region.GROUPS for c in group) == list(range(19))
    assert region.WIDTH == 24


def test_normalize_then_tile_preserves_all_labels_and_camera_identity():
    torch.manual_seed(5)
    soft = torch.rand(6, 19, 32, 88).half()
    target = region.tiles(soft)
    expected = soft.float()/soft.float().sum(1, keepdim=True)
    expected = expected.view(6, 19, 16, 2, 11, 8).mean((3, 5))
    torch.testing.assert_close(target, expected)
    torch.testing.assert_close(target.sum(1), torch.ones_like(target[:, 0]))
    shifted = region.assigned(target, 'shift')
    torch.testing.assert_close(target[:, :, :8], shifted[:, :, 8:], atol=0, rtol=0)
    torch.testing.assert_close(target.mean((2, 3)), shifted.mean((2, 3)))
    soft[0, :, 0, 0] = 0
    with pytest.raises(ValueError):
        region.tiles(soft)


def test_loss_is_native_nineteen_way_log_score_and_gradient():
    torch.manual_seed(7)
    z = torch.randn(2, region.WIDTH, 4, 7, dtype=torch.double, requires_grad=True)
    teacher = torch.randn(2, 19, 4, 7, dtype=torch.double).softmax(1)
    group, member = region.decomposition(z, teacher)
    scale = z[:, :9].softmax(1)
    q = torch.zeros_like(teacher)
    k = 9
    for i, ids in enumerate(region.GROUPS):
        p = scale[:, i:i+1]
        if len(ids) > 1:
            p = p*z[:, k:k+len(ids)].softmax(1)
            k += len(ids)
        q[:, ids] = p
    expected = -(teacher*q.log()).sum(1).mean()
    torch.testing.assert_close(group+member, expected, atol=1.e-13, rtol=0)
    g, = torch.autograd.grad(group+member, z)
    ref, = torch.autograd.grad(expected, z)
    torch.testing.assert_close(g, ref, atol=1.e-13, rtol=0)


def test_no_gradients_between_coarse_and_fine_groups_or_other_views():
    torch.manual_seed(11)
    raw = torch.randn(12, region.WIDTH, 16, 44, requires_grad=True)
    p = torch.randn(12, 19, 16, 11).softmax(1)
    g, m = region.objectives(raw, p, 'region')
    dg, = torch.autograd.grad(g, raw, retain_graph=True)
    dm, = torch.autograd.grad(m, raw)
    assert dg[:, 9:].count_nonzero() == dm[:, :9].count_nonzero() == 0
    changed = p.clone()
    # Change car, truck and bus identity while preserving group mass.
    changed[0, 13:16] = changed[0, [15, 13, 14]]
    coarse, fine = region.objectives(raw, changed, 'region')
    g2, = torch.autograd.grad(coarse, raw, retain_graph=True)
    m2, = torch.autograd.grad(fine, raw)
    torch.testing.assert_close(g2, dg, rtol=0, atol=1.e-10)
    torch.testing.assert_close(m2[1:], dm[1:], rtol=0, atol=0)
    assert not torch.equal(m2[0, 9:12], dm[0, 9:12])
    torch.testing.assert_close(m2[:, 12:], dm[:, 12:], rtol=0, atol=0)


def test_blank_and_group_have_no_hidden_member_training():
    raw = torch.randn(6, region.WIDTH, 16, 44, requires_grad=True)
    target = torch.zeros(6, 19, 16, 11)
    target[:, 0] = 1.
    # Road is a singleton, so a fully supported road view gives no fine loss.
    assert region.objectives(raw, target, 'region')[1].item() == 0.
    target.fill_(1./19)
    c, m = region.objectives(raw, target, 'group')
    grad, = torch.autograd.grad(c+m, raw)
    assert m == 0 and grad[:, 9:].count_nonzero() == 0 and grad[:, :9].norm() > 0.
    z = sum(region.objectives(raw, None, 'blank'))
    grad, = torch.autograd.grad(z, raw)
    assert z == 0 and grad.count_nonzero() == 0
    for x, y, arm in ((raw, target, 'blank'), (raw, None, 'region'), (raw, target, 'other'),
                      (raw[:5], target[:5], 'region'), (raw, target.requires_grad_(), 'shift')):
        with pytest.raises(ValueError):
            region.objectives(x, y, arm)


def test_reflect_undo_and_checkpoint_replay_can_reach_all_three_levels():
    torch.manual_seed(41)
    head = region.RegionHead()
    layers = tuple(torch.randn(6, c, h, w, requires_grad=True)
                   for c, h, w in ((256, 16, 44), (256, 32, 88), (512, 16, 44)))
    mask = torch.tensor([True, False, False, True, True, False])
    observed = head(*layers)
    mirrored = [spec.views.reflect(x, mask) for x in layers]
    restored = spec.views.reflect(checkpoint(head, *mirrored, use_reentrant=False), mask)
    torch.testing.assert_close(observed, restored, atol=3.e-6, rtol=1.e-5)
    target = torch.randn(6, 19, 16, 11).softmax(1)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        x = checkpoint(head, *mirrored, use_reentrant=False)
    value = sum(region.objectives(spec.views.reflect(x, mask), target, 'region'))
    assert value.dtype == torch.float32
    value.backward()
    for p in (*layers, *head.parameters()):
        assert p.grad.isfinite().all() and p.grad.norm() > 0.


def dummy():
    model = spec.Student.__new__(spec.Student)
    nn.Module.__init__(model)
    model.head = nn.Linear(4, 5)
    model.spatial = SimpleNamespace(variant=spec.views.train.BASE_MODEL)
    model.use_history = True
    model.weights = torch.ones(18)
    model.projector = None
    return model


def test_head_is_an_optimizer_parameter_but_not_a_deployed_parameter():
    model = dummy()
    with pytest.raises(ValueError):
        model.configure('blank', 0)
    model.projector = SimpleNamespace(split='train', teacher_sha256=spec.CACHE)
    before = torch.get_rng_state()
    model.configure('region', 0)
    assert torch.equal(before, torch.get_rng_state())
    assert set(model.head.region205.parameters()).issubset(model.head.parameters())
    state = nn.Sequential(model).state_dict()
    assert set(state) == {'0.head.weight', '0.head.bias'}
    assert all('region205' not in k for k in state._metadata)
    new = dummy()
    new.load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(ValueError):
        model.configure('group', 0)
    with pytest.raises(ValueError):
        spec.attach(SimpleNamespace(split='test'), {})


@pytest.mark.parametrize('arm', spec.ARMS)
def test_metadata_verifies_teacher_policy_without_reopening_camera_labels(arm):
    meta = dict(mode=arm, details=dict(experiment='v205', protocol=spec.PROTOCOL, teacher_sha256=spec.CACHE),
                teacher=spec.CACHE, model=spec.views.train.BASE_MODEL, use_history=True,
                temporal_objective='independent', seed=0, epochs=6,
                training=[dict(epoch=i+1, loss_region_group=float(arm != 'blank'),
                               loss_region_member=float(arm in ('region', 'shift')),
                               **{'region205_'+arm: 1.}) for i in range(6)])
    model = dummy()
    with patch.object(spec.city, 'load', side_effect=AssertionError):
        spec.restore(model, meta)
        assert model.active_mask is None and not hasattr(model.head, 'region205')
        with pytest.raises(ValueError):
            spec.restore(model, dict(meta, teacher=None))
        meta['training'][0]['loss_region_member'] = float('nan')
        with pytest.raises(ValueError):
            spec.restore(model, meta)
