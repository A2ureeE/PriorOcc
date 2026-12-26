"""Check parameter substitutions, simplifications and score bounds independently."""
from copy import deepcopy
from itertools import permutations

import numpy as np
import pytest
import torch

from tools.eval import components_v134 as v
from tools.eval import forecast_paths as fp


def sample():
    rng = torch.Generator().manual_seed(134)
    heads = []
    for _ in range(2):
        head = fp.PathHead('flux')
        head.occupancy = fp.PathHead('dual')
        with torch.no_grad():
            for param in head.parameters():
                param.copy_(torch.randn(param.shape, generator=rng))
        heads.append(head.eval())
    query = torch.randn((113, 6, 18), generator=rng).softmax(-1).half()
    query[:24, 1] = 0
    query[5:30, 3] = 0
    query[-10:, :2] = 0
    query[-1] = 0
    return heads, query


@torch.inference_mode()
def test_every_factorial_decision_against_original_heads():
    torch.set_num_threads(1)
    heads, x = sample()
    model = deepcopy(heads[0])
    assert len(set(v.factorial_recipe(i) for i in range(64))) == 64
    for k in range(5):
        decisions, _ = v.paired_predictions(x, v.parameters(heads, k))
        v.verify_predictions(x, k, heads, decisions)
        for i in range(64):
            for bit, key in enumerate(('occupancy.routes', 'occupancy.bias', 'routes',
                                       'bias', 'agreement', 'direction')):
                source = heads[(i >> bit) & 1]
                model.get_parameter(key).copy_(source.get_parameter(key))
            np.testing.assert_array_equal(model.decide(x, k).numpy(), decisions[i])


@torch.inference_mode()
def test_linear_shared_and_removed_history():
    heads, x = sample()
    for k in (0, 4):
        decisions, _ = v.paired_predictions(x, v.parameters(heads, k))
        for name, i, j in (('II', 0, 0), ('CI', 1, 0), ('CC', 1, 1)):
            model = deepcopy(heads[j])
            model.occupancy = heads[i].occupancy
            for suffix, ids in [('no_local_history', [3]), ('no_world_history', [1]),
                                ('no_image_history', [1, 3])]:
                y = x.clone()
                y[:, ids] = 0.
                expected = model.decide(y, k).numpy()
                np.testing.assert_array_equal(decisions[v.NAMES.index(name+'_'+suffix)], expected)
            model.agreement.zero_()
            model.direction.zero_()
            np.testing.assert_array_equal(decisions[v.NAMES.index(name+'_linear')], model.decide(x, k))
            model.routes.copy_(heads[i].occupancy.routes)
            np.testing.assert_array_equal(decisions[v.NAMES.index(name+'_share_gate')], model.decide(x, k))
            np.testing.assert_array_equal(decisions[v.NAMES.index(name+'_gate_only')],
                                          heads[i].occupancy.decide(x, k))


def test_convexity_bounds_cover_all_signed_changes():
    rng = torch.Generator().manual_seed(7134)
    delta = 2. * torch.rand((6000, 18), generator=rng, dtype=torch.float64) - 1.
    delta[:3] = torch.tensor([[-1.], [0.], [1.]])
    m, d = torch.randn((2, 18), generator=rng, dtype=torch.float64) * 2.5
    lower, upper = v.branch_bounds(delta, m, d)
    exact = (delta.abs()*m + delta*d).exp()
    assert (lower >= 0.).all()
    assert (lower <= exact + 1.e-12).all()
    assert (upper >= exact*(1. - 1.e-12) - 1.e-12).all()
    np.testing.assert_allclose(lower[1], 1.)
    np.testing.assert_allclose(upper[:3], exact[:3], atol=1.e-12, rtol=1.e-12)


def test_distinguish_exact_winner_from_linear_winner_and_ties():
    base = torch.zeros((3, 18))
    base[:, :2] = torch.tensor([[1., 1.], [.8, .2], [.6, .4]])
    zero = torch.zeros_like(base)
    delta = zero.clone()
    delta[2, 1] = .75
    g = torch.ones((2, 18))
    d = torch.zeros_like(g)
    exact = (base*delta.exp())[:, :17].argmax(1)
    report = v.certify((base, zero), (delta, zero), g, d, torch.ones(18),
                       torch.ones(3, dtype=torch.bool), exact)
    np.testing.assert_array_equal(report, [3, 2, 1, 2, 1, 1])
    with pytest.raises(AssertionError):
        v.certify((base, zero), (delta, zero), g, d, torch.ones(18),
                  torch.ones(3, dtype=torch.bool), torch.tensor([0, 0, 0]))


@torch.inference_mode()
def test_gate_first_bounded_fallback_and_shared_readout():
    heads, x = sample()
    for k in range(5):
        params = v.parameters(heads, k)
        batch, certificate = v.paired_predictions(x, params)
        for name, idx in v.ANCHORS.items():
            table = v.prepare_bounded(params, name)
            decision, work = v.bounded_decide(x, table)
            np.testing.assert_array_equal(decision, batch[idx])
            if name in ('CI', 'CC'):
                assert work == certificate[int(name == 'CC'), 2]
            empty = torch.zeros_like(x)
            empty[..., 17] = 1.
            none, work = v.bounded_decide(empty, table)
            assert (none == 17).all() and work == 0
        for j, (name, spec) in enumerate(v.RECIPES.items()):
            if spec.direction == spec.magnitude == 'zero':
                np.testing.assert_array_equal(v.compact_decide(x, params, name), batch[j])
    with pytest.raises(ValueError):
        v.compact_decide(x, params, 'CC')


def test_factor_attribution_against_720_orders_and_known_interaction():
    values = np.random.default_rng(3134).normal(size=(64, 2))
    terms = np.zeros((6, 2))
    for order in permutations(range(6)):
        before = 0
        for bit in order:
            after = before | (1 << bit)
            terms[bit] += (values[after]-values[before])/720.
            before = after
    predicted = np.stack([v.marginal(values, bit)[0] for bit in range(6)])
    np.testing.assert_allclose(predicted, terms, rtol=0., atol=1.e-12)
    np.testing.assert_allclose(predicted.sum(0), values[63]-values[0], rtol=0., atol=1.e-12)
    synthetic = np.array([7. * ((i & 9) == 9) for i in range(64)])
    assert v.marginal(synthetic, 0)[0] == pytest.approx(3.5)
    assert v.marginal(synthetic, 3)[0] == pytest.approx(3.5)
    assert v.marginal(synthetic, 0, 3)[0] == pytest.approx(7.)
    assert v.marginal(synthetic, 1, 3)[0] == pytest.approx(0.)
    with pytest.raises(ValueError):
        v.marginal(values, 2, 2)


@torch.inference_mode()
def test_full_linear_adapter_matches_independent_implementation():
    heads, x = sample()
    params = [v.parameters(heads, k) for k in range(5)]
    for name, spec in v.RECIPES.items():
        if (spec.direction != 'zero' or spec.magnitude != 'zero'
                or spec.gate_history != 'both' or spec.semantic_history != 'both'):
            continue
        head = v.linear_head(heads, name)
        assert head.mode == 'dual'
        for k in range(5):
            expected = v.compact_decide(x, params[k], name)
            np.testing.assert_array_equal(head.decide(x, k), expected)
    with pytest.raises(ValueError):
        v.linear_head(heads, 'CI')
    with pytest.raises(ValueError):
        v.linear_head(heads, 'CI_no_image_history')


@torch.inference_mode()
def test_summary_and_verified_shortcut_replay():
    heads, x = sample()
    gt = np.random.default_rng(32).integers(0, 18, len(x), dtype=np.uint8)
    batches = [(k, k, x, np.roll(gt, k), True) for k in range(5)]
    result = v.collect(heads, batches)
    v.validate(result, result['cm'][list(v.ANCHORS.values())])
    rows = v.verify_fast(heads, batches, result, 0)
    assert len(rows) == 40 and not any(r['cm_l1'] for r in rows)
    table = v.scores_by_recipe(result)
    table['scenes'] = list(v.scenes(result))
    assert len(table['summary']) == len(v.RECIPES)
    assert all(r['flipped_pct_3d'] >= 0 for r in table['summary'])
    base = table['summary'][v.ANCHORS['CC']]['delta_4d']
    total = sum(r['effect'] for r in table['effects'] if r['label'] == 'macro17' and r['task'] == '4d')
    assert abs(base-total) < 1.e-12
    detail = list(v.stability([(0, table), (1, table)]))
    assert detail[v.ANCHORS['CC']]['weak_seed_4d'] == pytest.approx(base)


@torch.inference_mode()
def test_ci_upper_record_roundtrip_centering_no_alias_and_exact_decision():
    heads, x = sample()
    records = [dict(semantic=h.record(), occupancy=h.occupancy.record()) for h in heads]
    original = deepcopy(records)
    result = v.ci_upper_record(*records)
    assert original == records
    assert result['semantic'] == records[0]['semantic']
    assert result['occupancy']['routes'] == records[1]['occupancy']['routes']
    assert result['occupancy']['bias'][17] == 0.
    b = np.array([r['occupancy']['bias'] for r in records], np.float32)
    np.testing.assert_array_equal(result['occupancy']['bias'], (b-b[:, 17:]).max(0))
    restored = fp.PathHead.restore('fixed_flux', result).eval()
    for k in range(5):
        batch, _ = v.paired_predictions(x, v.parameters(heads, k))
        np.testing.assert_array_equal(restored.decide(x, k), batch[v.NAMES.index('CI_upper')])
    result['semantic']['bias'][0] += 1
    result['occupancy']['routes'][0][0] += 1
    assert original == records
    with pytest.raises(ValueError):
        v.ci_upper_record({}, records[1])
    records[0]['occupancy']['bias'][1] = float('nan')
    with pytest.raises(ValueError):
        v.ci_upper_record(*records)


@torch.inference_mode()
def test_approximation_errors_and_real_union_control():
    from tools.eval import approximation_v134 as check
    heads, x = sample()
    y = np.random.default_rng(12).integers(0, 18, len(x), dtype=np.uint8)
    frames = [(k, k, x, y, False) for k in range(5)]
    probe = check.Probe(heads)
    joint = np.zeros((6, 5, 18, 18), dtype=np.int64)
    for scene, k, query, label, _ in frames:
        probe.update(scene, k, query, label)
        params = v.parameters(heads, k)
        for form in ('exact', *check.EXPERIMENTS['CI_upper']):
            name = 'CI_upper' if form == 'exact' else 'CI_upper_'+form
            pred = check.ci_upper_decide(query, params, form)
            np.testing.assert_array_equal(v.cpu.confusion(label, pred.numpy()),
                                          probe.cm[check.NAMES.index(name), scene, k])
        gate = (heads[0].occupancy(query, k).argmax(1) != 17) | (heads[1].occupancy(query, k).argmax(1) != 17)
        winner = heads[0](query, k)[:, :17].argmax(1)
        joint[scene, k] = v.cpu.confusion(label, winner.masked_fill(~gate, 17).numpy())
    probe.validate(v.collect(heads, frames), joint)
    assert not probe.errors[check.NAMES.index('CI_upper_bound'), ..., 0].sum()
    assert np.all((probe.errors[..., 6] >= 0.) & (probe.errors[..., 6] <= 1.000001))
    x = torch.tensor([-6., -2., 0., 1., 5.])
    for method in check.EXPERIMENTS['CI_upper']:
        for side in (0, 1):
            assert torch.as_tensor(check.approximate(x, method, side)).min() >= 0
    sample_table = check.describe(probe.cm, probe.errors, 0)
    assert len(sample_table['comparison']) == len(check.NAMES)
    assert len(sample_table['deviation']) == 6*len(check.NAMES)
    assert all(r['flips'] == 0 for r in sample_table['deviation'] if r['method'] == 'CI_upper_bound')


def test_motion_recovery_distinguishes_new_and_restored_hits():
    from tools.eval import motion_v134 as motion
    # II, CI, CC, CI_upper, union_I. The same-class and nonfree criteria differ.
    pred = np.array([[4, 4, 4, 7, 17], [4, 17, 17, 17, 17], [4, 17, 17, 17, 17],
                     [4, 4, 17, 7, 4], [4, 4, 4, 7, 17]])
    count, credit = motion.instance_counts(pred, 4)
    np.testing.assert_array_equal(count[3], [3, 4])
    np.testing.assert_array_equal(credit[0], [2, 1, 1, 0, 1])
    np.testing.assert_array_equal(credit[1], [3, 2, 1, 0, 1])


def test_box_track_and_voxel_weighting_are_distinct():
    from tools.eval import motion_v134 as motion
    hits = np.array([[[1, 1]], [[1, 2]], [[0, 3]]])
    voxel, box, track, n = motion.aggregate(hits, np.array([1, 2, 3]), np.array([0, 0, 1]))
    np.testing.assert_allclose(voxel[0], [100./3, 100.])
    np.testing.assert_allclose(box[0], [50., 100.])
    np.testing.assert_allclose(track[0], [37.5, 100.])
    assert n == 2


@torch.inference_mode()
def test_motion_uses_only_postprediction_groups_and_matches_full_readout():
    from tools.eval import approximation_v134 as check
    from tools.eval import motion_v134 as motion
    heads, x = sample()
    y = np.random.default_rng(7).integers(0, 18, len(x), dtype=np.uint8)
    y[:5] = [4, 4, 4, 17, 17]
    ids = np.arange(len(x))*7 + 3
    class Strata:
        def subsets(self, i, t):
            assert i == 10 and t == 14
            yield 'a', 4, 'moving', 'entered', ids[:3]
            yield 'a', 4, 'moving', 'vacated', ids[3:5]
    parts = [(0, 4, x[s], y[s], False, 10, 14, ids[s]) for s in (slice(0, 33), slice(33, None))]
    data = motion.collect(parts, motion.Readout(heads), Strata(), {14: (ids, y)})
    previous = v.collect(heads, [(0, 4, x, y, True)])
    second = check.Probe(heads)
    second.update(0, 4, x, y)
    motion.check_data(data, previous, {'cm': second.cm})
    rows = motion.motion_rows(data)
    assert len(rows['motion']) == 2*len(motion.METHODS)
    assert len(rows['by_track']) == len(rows['recovery']) == 4
    with pytest.raises(AssertionError):
        motion.collect(parts, motion.Readout(heads), Strata(), {14: (ids+1, y)})
