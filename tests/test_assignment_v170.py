import numpy as np
import pytest
import torch

from tools.eval import probe_v170 as p
from tools.eval import summarize_v170 as s
from tools.eval import share_v170 as sharing
from tools.eval import pair_gain_v170 as gain


def test_depth_order_keeps_associations_and_repetitions():
    pairs = torch.tensor([[15, 5, 2, 7, 4], [15, 2, 5, 4, 7]])
    torch.testing.assert_close(p.order(pairs), torch.tensor([[15, 2, 5, 4, 7]]*2))
    for broken in ([15, 5, 5, 7, 4], [15, 2, 5, 4, 4], [15, 2, 5, -1, 4]):
        with pytest.raises(ValueError):
            p.order(torch.tensor([broken]))


def test_conditional_log_odds_cancel_both_marginals():
    a, b, c, f = torch.tensor([[0], [1], [0], [1]])
    logits = torch.tensor([[0., 2.], [1., 1.]], dtype=torch.float64)
    for row in (torch.zeros(2, 1), torch.tensor([[21.], [-24.]])):
        for col in (torch.zeros(1, 2), torch.tensor([[-18., 15.]])):
            joint = (logits+row+col).exp()
            q = joint/joint.sum(1, keepdim=True)
            for table in (q, joint):
                odds, _ = p.swap(table, a, b, c, f)
                torch.testing.assert_close(odds, torch.tensor([-2.], dtype=torch.float64))
            avg = joint.sum(0)/joint.sum()
            assert p.swap(avg.expand(2, -1), a, b, c, f)[0].item() == 0.


def test_pair_and_hit_keep_discarded_truth_separate():
    u = torch.zeros(p.HW*88, 1)
    v = torch.zeros(1, 1, 17)
    u[0], u[p.HW], v[0, 0, 4], v[0, 0, 7] = 1, -1, 1, -1
    q = (u[::p.HW][:2]@v[0]).softmax(-1)
    avg = (.75*q[0]+.25*q[1]).expand_as(q)
    index = torch.full((1, 88), -1, dtype=torch.long)
    index[0, :2] = torch.arange(2)
    depth = torch.zeros(1, 88)
    depth[0, :2] = torch.tensor([.75, .25])
    x = dict(u=u, v=v, gain=torch.tensor(1.), index=index, raw=q, avg=avg, actual=avg, mean=True,
             depth=depth, anchor=q[:1])
    pairs = torch.tensor([[0, 1, 0, 7, 4], [0, 0, 3, 4, 7]])
    result = p.pack_pairs(x, pairs)
    assert result['plive'].tolist() == [True, False]
    assert result['podds'].tolist() == [4., 2.]
    assert result['pgap'][0] > 0 and result['pgap'][1] == 0
    hits = torch.tensor([[0], [1], [3], [0]]), torch.tensor([[4], [7], [7], [-1]])
    saved = p.pack_hits(x, hits)
    assert saved['hc'].tolist() == [4, 7, 7]
    assert saved['hraw_label'].tolist() == [4, 7, 255]
    assert saved['havg_label'].tolist() == [4, 4, 255]
    assert saved['hlive'].tolist() == [True, True, False]
    assert saved['hclass'].tolist() == [4, 4, 4]
    with pytest.raises(ValueError, match='tie'):
        p.pack_pairs(dict(x, actual=q), pairs)


def test_canonical_key_is_class_order_invariant_but_depth_specific():
    a, b, c, d = np.array([[0, 0, 1, 0], [5, 5, 5, 5], [4, 7, 7, 1], [7, 4, 4, 7]], np.uint8)
    key = s.pair_keys(a, b, c, d)
    assert key[0] == key[1] and len(set(key)) == 3
    with pytest.raises(ValueError):
        s.pair_keys(a, a, c, d)


def test_exact_cross_block_control_against_brute_force():
    key = np.array([1, 1, 1, 1, 2, 2, 3])
    block = np.array([0, 0, 1, 2, 0, 0, 0])
    positive = np.array([0, 1, 0, 1, 1, 0, 1], dtype=bool)
    credit = np.array([.5, 1, .5, 1, 1, 0, 1])
    selected, baseline, opposite = s.matching(key, block, positive, credit)
    for i in range(len(key)):
        ids = np.flatnonzero((key == key[i]) & (block != block[i]))
        assert selected[i] == bool(len(ids))
        if len(ids):
            null = [credit[i] if positive[i] == positive[j] else 1.-credit[i] for j in ids]
            assert baseline[i] == pytest.approx(np.mean(null))
        assert opposite[i] == int((positive[i] != positive[ids]).sum())
    assert s.null_row(np.arange(len(key)), credit, (selected, baseline, opposite))['edges'] == 3


def test_marginal_preference_and_tie_get_exactly_chance_under_opposite_matching():
    key = np.zeros(20, dtype=int)
    block = np.arange(20)
    positive = block != 0
    for accuracy in (positive.astype(float), np.full(20, .5), np.ones(20)):
        values = s.matching(key, block, positive, accuracy)
        result = s.null_row(block, accuracy, values)
        assert result['balanced'] == pytest.approx(100. if accuracy.min() == 1. else 50.)
        if accuracy.min() == 0.:
            assert result['observed'] == 95.
            assert result['null'] == pytest.approx(95.)
            assert result['excess'] == pytest.approx(0., abs=1.e-12)


def test_opposite_ranking_excludes_same_frame_and_cancels_fixed_bias():
    rng = np.random.default_rng(123)
    key = rng.integers(0, 6, 220)
    blocks = rng.integers(0, 10, 220)
    orientation = rng.random(220) > .3
    bias = np.where(orientation, 1., -1.)*(key+1)
    odds = rng.integers(-2, 3, 220)+rng.choice([0., 3.e-7], size=220)
    expected = []
    for i in range(len(key)):
        take = (key == key[i]) & (blocks != blocks[i]) & (orientation != orientation[i])
        expected.append(2*s.orientation_score(odds[i]+odds[take]).sum())
    for x in (odds, odds+bias):
        np.testing.assert_array_equal(expected, s.matched_ranking(key, blocks, orientation, x))
    _, _, edges = s.matching(key, blocks, orientation, s.orientation_score(bias))
    np.testing.assert_array_equal(edges, s.matched_ranking(key, blocks, orientation, bias))


def example():
    # Two repeated near-positive annotations, one reversed, and one other-scene pair.
    frame = np.array([39, 39, 40, 79], np.int16)
    live = np.array([1, 1, 1, 0], bool)
    first = np.array([4, 4, 7, 4], np.uint8)
    return dict(hf=frame, hp=np.zeros(4, np.int16), hc=first, hd=np.zeros(4, np.uint8),
                hdepth=np.array([0, 0, 1, 2], np.uint8), hlive=live, hclass=first, hmass=np.full(4, .1),
                hprior=np.full(4, .8), hraw=np.array([.8, .8, .5, 0.]), havg=np.array([.4, .4, .5, 0.]),
                hraw_label=np.array([4, 4, 7, 255], np.uint8), havg_label=np.array([4, 4, 4, 255], np.uint8),
                pfm=frame, pp=np.zeros(4, np.int16), pn=np.zeros(4, np.uint8), pf=np.full(4, 3, np.uint8),
                pc=first, py=11-first, plive=live, podds=np.array([1, 1, -1, 0]), pgap=np.array([.1, .1, -.1, 0]))


def test_actual_and_pre_average_assignments_are_separate():
    x = example()
    masks = {'p': x['plive'], 'h': x['hlive']}
    pairs = [r for kind, r in s.pair_rows(x, 'raymean', 0, masks, False)
             if kind == 'pairs' and r['scene'] == 'all' and r['label'] == 'all']
    assert pairs[0]['n'] == 4 and pairs[0]['out_acc'] is None
    assert pairs[0]['latent_acc'] == 62.5
    assert pairs[1]['n'] == 3 and pairs[1]['coverage'] == 75.
    assert pairs[1]['ray_acc'] == 50.
    assert pairs[1]['latent_acc'] == pytest.approx(200./3)
    assert pairs[1]['out_acc'] == 50. and pairs[1]['out_bits'] == 0.
    hits = [r for r in s.hit_rows(x, 'raymean', 0, masks, False)
            if r['scope'] == r['scene'] == r['label'] == 'all']
    assert hits[0]['depth_hit'] == 50. and hits[0]['depth_1bin'] == 75.
    assert hits[1]['raw_hit'] == 100.
    assert hits[1]['out_hit'] == pytest.approx(200./3)
    assert hits[1]['raw_bits'] == pytest.approx(2./3)
    assert hits[1]['out_bits'] == 0. and hits[1]['out_mass_rel'] == 0.


def test_equal_seed_scores_and_exact_contrasts():
    rows = []
    for name, value in zip(('before', *s.cross.ARMS), (0., 5., 3., 4., 1.)):
        for seed in (0, 1):
            r = s.header(name, seed, 'common', 'all', -1, 7, 10)
            rows.append(dict(r, score=value+seed))
    means = s.score_pair(rows)
    effects = {r['name']: r['score'] for r in s.contrasts(means, True)}
    assert effects['reflect_minus_before'] == 5.
    assert effects['assign_main'] == 2.5
    assert effects['pair_main'] == 1.5
    assert effects['interaction'] == -1.
    means[0]['n'] = 6
    with pytest.raises(ValueError, match='denominators'):
        list(s.contrasts(means, True))


def test_only_reviewed_optional_callback_change_is_accepted():
    old, new = [{s.V7: digest, 'other.py': 'same'} for digest in s.V7_VERSIONS]
    s.verify_sources(old, new)
    s.verify_sources(new, old)
    for alt in ({**new, 'other.py': 'different'}, {**new, s.V7: 'different'}, {s.V7: old[s.V7]}):
        with pytest.raises(ValueError, match='source change'):
            s.verify_sources(old, alt)


def test_vehicle_records_show_dropped_and_avg_errors():
    x = example()
    out = list(s.vehicle_rows(x, 'raymean', 0, {'h': x['hlive']}, False))
    base = [r for r in out if r['scene'] == r['support'] == 'all']
    assert len(base) == 4
    for r in base:
        assert r['n'] == r['dropped'] + sum(r[k] for k in s.LABELS) == 3
        assert r['dropped'] == int(r['branch'] != 'anchor')
    for r in out:
        if r['support'] == 'common':
            assert r['dropped'] == 0


def test_first_hit_strata_do_not_mix_cameras_or_frames():
    f = np.array([1, 1, 1, 1, 2, 2])
    p = np.array([0, 0, 704, 704, 0, 0])
    c = np.array([3, 10, 4, 4, 3, 10])
    result = s.mass.strata(f, p, c, np.array([1]), np.array([0]))
    np.testing.assert_array_equal(result, [2, 2, 0, 0, 1, 1])
    with pytest.raises(ValueError, match='mixed'):
        s.mass.strata(f, p, c, np.array([1]), np.array([704]))


def test_joint_accounting_distinguishes_admission_depth_marginal_and_assignment():
    a = s.mass.Evidence(np.array([1, 1, 0, 0], bool), *[np.full(4, v) for v in (.6, .2, .5, .7)])
    b = s.mass.Evidence(np.array([1, 0, 1, 0], bool), *[np.full(4, v) for v in (.4, .1, .3, .2)])
    raw = s.mass.components(a, b)
    np.testing.assert_allclose(raw['delta'], [.34, .42, -.08, 0.])
    np.testing.assert_allclose(raw['support'], [0., .42, -.08, 0.])
    np.testing.assert_allclose(raw['depth'], [.09, 0., 0., 0.])
    np.testing.assert_allclose(raw['marginal'], [.1, 0., 0., 0.])
    np.testing.assert_allclose(raw['anchor'], [.05, 0., 0., 0.])
    np.testing.assert_allclose(raw['assignment'], [.15, 0., 0., 0.])
    grouped = s.mass.aggregate(np.arange(4), a, b)
    all_cells = [r for r in s.mass.report('example', 0, grouped)
                 if r['scene'] == r['label'] == r['scope'] == 'all'][0]
    assert all_cells['delta'] == pytest.approx(17.)
    assert all_cells['n'] == 4
    reversed_terms = s.mass.components(b, a)
    for name in ('support', 'depth', 'anchor', 'marginal', 'assignment', 'delta'):
        np.testing.assert_allclose(raw[name], -reversed_terms[name])


def test_uniform_floor_pooling_preserves_masses_in_different_cameras():
    mass = torch.tensor([1., 5., 4., 2., .5], dtype=torch.float64, requires_grad=True)
    m = mass/88.
    pixel = torch.tensor([0, 0, 704, 704, 704])
    q = torch.eye(17, dtype=torch.float64)[:5].requires_grad_()
    result = sharing.share(q, m, pixel, 705)
    torch.testing.assert_close(result.sum(1), torch.ones(5, dtype=q.dtype))
    torch.testing.assert_close(result[0], .5*(q[0]+q[1]))
    torch.testing.assert_close(result[1], .1*q[0]+.9*q[1])
    torch.testing.assert_close(result[4], .4*q[2]+.4*q[3]+.2*q[4])
    for i in (0, 704):
        idx = pixel == i
        torch.testing.assert_close((m[idx, None]*result[idx]).sum(0), (m[idx, None]*q[idx]).sum(0))
    result[:, 0].sum().backward()
    assert mass.grad.abs().sum() > 0 and q.grad.abs().sum() > 0
    assert torch.isfinite(mass.grad).all() and torch.isfinite(q.grad).all()


def test_depth_ranking_and_unequal_ties():
    mass = torch.tensor([[.2, .2, .5, .1], [.9, .1, .0, .0]])
    live = torch.tensor([[True, True, False, True], [False, True, False, False]])
    all_bins, selected = sharing.ranks(mass, live)
    assert all_bins.tolist() == [[2, 3, 1, 4], [1, 2, 3, 4]]
    assert selected[live].tolist() == [1, 2, 3, 1]


def test_pair_quality_maps_hits_with_same_camera_depth_and_class():
    x = dict(hf=np.array([39, 39, 39, 39]), hp=np.array([0, 704, 0, 0]),
             hd=np.array([0, 0, 3, 0]), hc=np.array([4, 4, 7, 6]), hlive=np.ones(4, bool),
             pfm=np.array([39, 39]), pp=np.array([0, 0]), pn=np.array([0, 0]),
             pf=np.array([3, 3]), pc=np.array([4, 6]), py=np.array([7, 7]),
             plive=np.ones(2, bool))
    a, b = s.quality.endpoints(x)
    np.testing.assert_array_equal(a, [0, 3, 2, 2])
    np.testing.assert_array_equal(b, [2, 2, 0, 3])
    x['hc'][0] = 1
    with pytest.raises(ValueError, match='quadrant'):
        s.quality.endpoints(x)


def test_positive_log_odds_can_hide_two_lower_true_class_scores():
    a = np.array([.5, 1.2, 1.])
    b = np.array([.6, 1.1, 1.])
    swapped = np.array([.01, .8, 1.])
    f = gain.features(a, b, np.log(a*b/swapped))
    np.testing.assert_allclose(f['swap_bits'], np.log2(swapped))
    np.testing.assert_allclose(f['unordered_bits'], np.log2((a*b+swapped)/2.))
    result = gain.measure(f, np.ones(3, bool))
    assert result['wins'] == 2
    assert result['both_down_among_wins'] == result['product_down_among_wins'] == 50.
    assert result['both_up_among_wins'] == 50.
