"""Brute-force checks for the v129 paired gate and scene calibrator."""
import numpy as np
import pytest

from tools.eval import exchange_heads_v129 as v


def synthetic(nscene=6, steps=5):
    rng = np.random.default_rng(29)
    hist = np.zeros((nscene, steps, 5, 2, 18, 17, 18), np.int64)
    raw = {}
    for scene in range(nscene):
        for k in range(steps):
            n = 113
            g, s = rng.random((2, n, 18))
            g[:, 17] *= 2.5
            s *= s
            g[:3], s[:3] = 0., 0.
            g[1, 17] = 1.
            g[2, (7, 17)], s[2, (0, 4)] = 1., 1.
            y = rng.integers(0, 18, n, dtype=np.uint8)
            y[::4] = 17
            y[5::4] = s[5::4, :17].argmax(1)
            v.add_profile(hist[scene, k], y, *v.boundary(g, s))
            raw[(scene, k)] = (g, s, y)
    return v.candidates(hist), raw


def test_exact_zero_ties_and_conditional_mass():
    panel, raw = synthetic(1, 1)
    g, s, y = raw[0, 0]
    saved = np.where(g.argmax(1) == 17, 17, s[:, :17].argmax(1))
    np.testing.assert_array_equal(v.decide(g, s, np.zeros((17, 3))), saved)
    np.testing.assert_array_equal(panel[0, 0, 0], v.cpu.confusion(y, saved))
    assert list(saved[:3]) == [0, 17, 0]
    relative = s[:, :17] / np.maximum(s[:, :17].max(1, keepdims=True), 1.e-8)
    merged = relative * g[:, :17].max(1, keepdims=True)
    expected = np.where(merged.sum(1) >= g[:, 17], s[:, :17].argmax(1), 17)
    np.testing.assert_array_equal(v.decide(g, s, np.tile((0, -1, 0), (17, 1))), expected)
    with pytest.raises(ValueError):
        v.boundary(g[:, :17], s)
    with pytest.raises(ValueError):
        v.boundary(-g, s)
    with pytest.raises(ValueError):
        v.decide(g, s, np.zeros((3, 3)))


def test_all_binned_policies_equal_brute_force():
    panel, raw = synthetic(1, 1)
    g, s, y = raw[0, 0]
    assert len(v.COEFFICIENTS) == len(set(map(tuple, v.COEFFICIENTS))) == 405
    for j, triple in enumerate(v.COEFFICIENTS):
        pred = v.decide(g, s, np.tile(triple, (17, 1)))
        np.testing.assert_array_equal(panel[0, 0, j], v.cpu.confusion(y, pred))


def test_group_decisions_are_additive_and_geometry_certificate_exact():
    panel, raw = synthetic()
    stats = v.sufficient(panel)
    fits, _ = v.choose_rules(stats, range(5))
    changes, certificate = v.fit_values(stats, range(5))
    rng = np.random.default_rng(596)
    fits['mixed'] = rng.integers(0, len(v.COEFFICIENTS), 17)
    base = panel[:5, :, 0].sum(0)
    for method, chosen in fits.items():
        actual = sum(v.assemble(panel[i], chosen) for i in range(5))
        for k in range(5):
            g, s, y = raw[0, k]
            pred = v.decide(g, s, v.COEFFICIENTS[chosen])
            np.testing.assert_array_equal(v.assemble(panel[0], chosen)[k], v.cpu.confusion(y, pred))
        direct = v.ref.miou(actual) - v.ref.miou(base)
        terms = changes[0][:, chosen, np.arange(17)].mean(-1)
        np.testing.assert_allclose(terms, direct, atol=1.e-12, rtol=0.)
        rule_ok = certificate[:, chosen, np.arange(17)].sum(-1) >= 0
        np.testing.assert_array_equal(rule_ok, v.ref.iou(actual)[:, 17] >= v.ref.iou(base)[:, 17])
        if method in ('group_safe', 'shape_safe', 'group_offset',
                      'group_ambiguity', 'group_disagreement'):
            assert rule_ok.all() and direct.min() >= -1.e-12


def test_no_held_scene_in_fitting_even_for_second_deletion():
    panel, _ = synthetic()
    for ids in (range(6), [0, 2, 3, 4, 5]):
        fitids = [i for i in ids if i != 2]
        old, old_log = v.choose_rules(v.sufficient(panel), fitids)
        changed = panel.copy()
        changed[2] += 10000
        changed[1] += 10000 * (1 not in ids)
        new, new_log = v.choose_rules(v.sufficient(changed), fitids)
        assert old_log == new_log
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])
    with pytest.raises(ValueError):
        v.fit_values(v.sufficient(panel), [0, 0, 1])


def test_paired_controls_and_same_gate_invariant():
    data = dict(joint=np.zeros((6, 5, 2, 2, 17, 17, 18), np.int64))
    rng = np.random.default_rng(729)
    y, i, c = rng.integers(0, 17, size=(3, 2500))
    y[::6] = 17
    ai, ac = rng.integers(0, 2, size=(2, len(y)))
    np.add.at(data['joint'][0, 0], (ai, ac, i, c, y), 1)
    direct = np.stack([v.cpu.confusion(y, np.where(gate, sem, 17))
                       for sem in (i, c) for gate in (ai, ac)])
    data.update(frames=direct[None], keys=np.array([[0, 0, 0, 0]]))
    np.testing.assert_array_equal(v.cross_counts(data)[:, 0, 0], direct)
    alternatives = v.paired_controls(data['joint'])
    for name, gate in [('either_open', ai | ac), ('both_open', ai & ac),
                       ('same_label', np.where(ai == ac, ai, i == c)),
                       ('different_label', np.where(ai == ac, ai, i != c))]:
        np.testing.assert_array_equal(alternatives[name][0, 0],
                                      v.cpu.confusion(y, np.where(gate, c, 17)))
    expanded = v.expansion_controls(data['joint'])
    extra = np.where((ac == 1) & (i == c), c, 17)
    np.testing.assert_array_equal(expanded['expand_agree'][0, 0],
                                  v.cpu.confusion(y, np.where(ai, i, extra)))


def test_attribution_sums_to_original_over_unequal_steps():
    rng = np.random.default_rng(925)
    joint = np.zeros((6, 5, 2, 2, 17, 17, 18), np.int64)
    joint[0, :2] = rng.integers(0, 3, size=joint[0, :2].shape)
    joint[5, 4] = rng.integers(0, 8, size=joint[5, 4].shape)
    oi, oc, si, sc = np.indices((2, 2, 17, 17))
    raw = np.stack([v.apply_hard(joint, np.where(g, s, 17)) for s in (si, sc) for g in (oi, oc)])
    event = list(v.event_parts(joint, raw))
    edit = list(v.transitions(joint, raw))
    terms = list(v.factorial(raw))
    for name, step in zip(v.TASKS, range(2)):
        truth = (v.ref.miou(raw[3].sum(0)) - v.ref.miou(raw[0].sum(0)))[step]
        for items in (event, edit):
            total = sum(r['macro_part'] for r in items if r['task'] == name)
            np.testing.assert_allclose(total, truth, rtol=0., atol=1.e-12)
        for row in (r for r in terms if r['task'] == name):
            assert abs(row['gate'] + row['semantic'] - row['total']) < 1.e-12
            assert abs(row['gate_if_C'] - row['gate_if_I'] - row['interaction']) < 1.e-12


def test_only_identity_survives_a_flat_inner_objective():
    panel, _ = synthetic(3)
    panel[...] = panel[:, :, :1]
    fits, _ = v.choose_rules(v.sufficient(panel), [0, 1, 2])
    assert all((choice == 0).all() for choice in fits.values())


def test_window_removes_clips_crossing_both_boundaries():
    frames = np.zeros((17, 4, 18, 18), np.int64)
    keys = [(0, 0, i, i) for i in range(14)]
    keys.extend([(0, 3, 0, 3), (0, 4, 1, 5), (1, 3, 1, 4)])
    rows = list(v.block_deletions(dict(keys=np.array(keys), frames=frames),
                                  np.zeros((4, 6, 5, 18, 18), np.int64)))
    selected = [row for row in rows if row['first'] == '3']
    assert len(selected) == 3
    # Includes 3..10, the history of 11 and 12, and the two earlier forecasts.
    assert all(row['removed'] == 12 for row in selected)
