"""Numerical checks for the joint synthetic prior audit. No torch or dataset."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


def load_probe():
    path = Path(__file__).resolve().parents[1] / 'tools/eval/probe_prior_reliance.py'
    spec = importlib.util.spec_from_file_location('probe_prior_reliance', path)
    probe = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(probe)
    finally:
        sys.path.pop(0)
    return probe


p = load_probe()


def setup_case():
    rng = np.random.default_rng(121)
    bank = rng.normal(size=(p.CLASSES, 3, p.FEATURES))
    data = p.sample(rng, bank, 17)
    x, _, y, _ = data
    seg = p.fit(x.reshape(-1, p.FEATURES), y.ravel(), p.CLASSES, 23, steps=3)
    params = p.init(seg, 82)
    params[8][:] = rng.normal(scale=.2, size=params[8].shape)
    return params, data


@pytest.mark.parametrize('mode', p.MODES)
def test_joint_gradient(mode):
    params, data = setup_case()
    x, cues, labels, depth = data

    def loss():
        _, raw = p.forward(params[:4], x.reshape(-1, p.FEATURES))
        _, tx, _ = p.fuse(params, x, cues, p.side_input(raw, mode), mode)
        _, logits = p.forward(params[4:8], tx)
        cls = -np.log(p.softmax(raw)[np.arange(labels.size), labels.ravel()]).mean()
        geom = -np.log(p.softmax(logits)[np.arange(len(depth)), depth[:, 0]]).mean()
        return geom + p.AUX * cls

    grads = p.gradients(params, data, mode)
    assert len(grads) == (10 if mode == 'gate' else 8)
    rng = np.random.default_rng(92)
    for weight, grad in zip(params, grads):
        direction = rng.normal(size=weight.shape)
        original = weight.copy()
        eps = 1.e-6
        weight[:] = original + eps * direction
        plus = loss()
        weight[:] = original - eps * direction
        minus = loss()
        weight[:] = original
        np.testing.assert_allclose((plus - minus) / (2 * eps), (grad * direction).sum(),
                                   rtol=1.e-5, atol=1.e-8)


def test_no_prior_control_and_replay():
    params, data = setup_case()
    for mode in p.MODES:
        a = p.audit(params, data, mode)
        assert a == p.audit(params, data, mode)
        assert abs(a['shuffle_pp']) <= a['shuffle_flip'] + 1e-10
        assert abs(a['zero_pp']) <= a['zero_flip'] + 1e-10
        if mode == 'late':
            assert all(a[k] == 0 for k in a if k.startswith(('shuffle_', 'zero_')))
    rows = p.experiment(1, steps=(1, 3), test_size=64)
    assert len(rows) == len(p.MODES) * 2
    assert all(np.isfinite(r['acc']) for r in rows)


def test_uniform_posterior_is_neutral_and_common_shift_only_changes_raw():
    rng = np.random.default_rng(51)
    logits = rng.normal(size=(64, p.CLASSES))
    shifted = logits + rng.normal(size=(64, 1))
    assert not np.allclose(p.side_input(logits, 'logits'), p.side_input(shifted, 'logits'))
    for mode in ('direct', 'gate'):
        np.testing.assert_allclose(p.side_input(logits, mode), p.side_input(shifted, mode))
        np.testing.assert_allclose(p.side_input(np.ones_like(logits), mode), 0.)
