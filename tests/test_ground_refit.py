"""Checks for train-only ground supervision, class competition and the sparse audit."""
from copy import deepcopy
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F


training = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                                'tools/eval/probe_ground_training.py')))
r = training.r
fold = r.fold


def test_fit_is_ordinary_ridge_with_a_penalized_intercept():
    x = torch.tensor([[1., 2.], [1., 2.], [4., 8.]], dtype=torch.double)
    y = torch.tensor([[0., 2.], [1., 3.], [2., 1.]], dtype=torch.double)
    # Include collinear columns to test the regularization.
    solution = fold.fit_change(x, y, .05)
    augmented = torch.cat([F.pad(x, (0, 1), value=1.), (.15**.5)*torch.eye(3, dtype=x.dtype)])
    ref = torch.linalg.lstsq(augmented, F.pad(y, (0, 0, 0, 3))).solution
    torch.testing.assert_close(solution, ref)
    torch.testing.assert_close(fold.fit_change(x, y[:, 0], .05), solution[:, 0])
    with pytest.raises(ValueError):
        fold.fit_change(x[:0], y[:0])


def test_actual_linear_layer_has_no_new_weights_but_can_displace_pedestrian():
    layer = torch.nn.Linear(3, 54)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    with torch.no_grad():
        layer.bias[18+7] = 1.
    original = deepcopy(layer)
    change = torch.tensor([0., 1., 0., 4.])
    fold.update_layer(layer, 1, change)
    assert list(layer.state_dict()) == list(original.state_dict())
    x = torch.zeros(1, 3)
    before = original(x).view(3, 18)
    after = layer(x).view(3, 18)
    assert before[1].argmax() == 7 and after[1].argmax() == 13
    torch.testing.assert_close(before.sum(1), after.sum(1))
    assert (after != before).nonzero().tolist() == [[1, 11], [1, 13]]
    with pytest.raises(ValueError):
        fold.update_layer(layer, 3, change)


def test_teacher_flips_and_repairs_are_different_targets():
    gt = torch.tensor([11, 13, 11, 7, 13])
    pred = torch.tensor([13, 11, 11, 11, 7])
    logits = F.one_hot(pred, 18).float()
    signal = torch.tensor([-1., 3., 2., 3., 5.])
    y = fold.targets(logits, gt, signal)
    # A tie keeps the original class. Non-ground predictions have a zero target.
    assert y['flip'].tolist() == [0, 8, 8, 8, 0]
    assert y['repair'].tolist() == [0, 8, 0, 0, 0]
    assert y['margin'][-1] == 0


def test_exact_sparse_replay_matches_full_head_even_when_other_winners_change():
    ids = range(350400, 350402)
    data = r.m.dataset(ids, 'transverse', 'baseline')
    net = r.s.Readout(height=False, width=data.features.size(1), grouped=True).eval()
    changed = deepcopy(net)
    fold.update_layer(changed.layers[-1], r.LEVEL, torch.full((65,), .5))
    layers = dict(base=net.layers[-1], changed=changed.layers[-1])
    report, _ = r.score(data, 'transverse', net, layers, ids)
    np.testing.assert_array_equal(report['base'][0], r.s.evaluate(net, data))
    np.testing.assert_array_equal(report['changed'][0], r.s.evaluate(changed, data))
    assert not np.array_equal(report['base'][0], report['changed'][0])


def test_conditional_loss_only_redistributes_two_logit_gradients():
    y = torch.tensor([11, 13, 7])
    data = SimpleNamespace(target=torch.stack((torch.full_like(y, 2), y), 1))
    x = torch.randn(3, 18, requires_grad=True)
    changes = dict(local=torch.tensor([.8, -.8, 0.]))
    base = F.cross_entropy(x, y)
    obj = training.objective(data, 'local', changes)(base, x, torch.arange(3))
    d = torch.autograd.grad(obj-base, x)[0]
    assert not d[2].any()
    torch.testing.assert_close(d[:, 11], -d[:, 13])
    assert d[:, 11].abs().sum() > 0
    assert d[:, [i for i in range(18) if i not in (11, 13)]].abs().sum() == 0


def test_no_evidence_does_not_remove_a_group():
    w = training.redistribute(torch.tensor([0., 0., 2., 0.]), torch.tensor([0, 0, 1, 1]))
    torch.testing.assert_close(w, torch.tensor([1., 1., 2., 0.]))


def test_location_control_keeps_each_scene_and_original_class_histogram():
    scene = torch.arange(3).repeat_interleave(40)
    winner = torch.tensor([11, 13, 17, 7]).repeat(30)
    flips = torch.zeros_like(winner).float()
    flips[::8] = 8.
    flips[1::8] = -8.
    ctrl = r.permute_flips(flips, scene, winner, 51)
    assert not torch.equal(ctrl, flips)
    for s in range(3):
        for c in (11, 13, 17, 7):
            mask = (scene == s) & (winner == c)
            torch.testing.assert_close(ctrl[mask].sort().values, flips[mask].sort().values)


def test_evaluators_agree_on_unchanged_head_and_ground_slices():
    ids = range(350500, 350502)
    data = r.m.dataset(ids, 'median', 'baseline')
    net = r.s.Readout(height=False, width=data.features.size(1), grouped=True).eval()
    sparse, a = r.score(data, 'median', net, {'base': net.layers[-1]}, ids)
    dense, b = training.score(data, 'median', {'base': net}, ids)
    for x, y in zip(sparse['base'][:2], dense['base'][:2]):
        np.testing.assert_array_equal(x, y)
    mask = a[2] >= 0
    for x, y in zip(a, b):
        torch.testing.assert_close(x[mask], y)
    torch.testing.assert_close(sparse['base'][-1][mask], dense['base'][-1])
