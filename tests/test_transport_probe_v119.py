import numpy as np
import torch

from tools.eval import transport_probe_v119 as tp


def _scene():
    now = torch.zeros(9, 9, 2, 18)
    now[..., 17] = 1.
    now[4, 4, 0, [4, 17]] = torch.tensor([.8, .2])
    now[4, 4, 1, [7, 17]] = torch.tensor([.2, .8])
    return now


def _apply(now, xy, v, step, mode):
    lookup, val, stats = tp.shifted(now, xy, v, step, mode)
    idx = lookup[:-1].reshape(now.shape[:2])
    out = now.clone()
    out[idx >= 0] = val[idx[idx >= 0]]
    return out, stats


def test_shift_moves_only_winning_class_at_original_height():
    now = _scene()
    xy = tp.sources(now)
    assert xy.tolist() == [[4, 4]]
    v = torch.tensor([[.8, -1.6]])
    moved, _ = _apply(now, xy, v, 1, 'forward')
    reverse, _ = _apply(now, xy, v, 1, 'reverse')
    both, _ = _apply(now, xy, v, 1, 'unsigned')
    torch.testing.assert_close(moved[5, 2, 0], now[4, 4, 0])
    torch.testing.assert_close(reverse[3, 6, 0], now[4, 4, 0])
    torch.testing.assert_close(moved[:, :, 1], now[:, :, 1])
    torch.testing.assert_close(moved[4, 4, 0, 17], torch.tensor(1.))
    torch.testing.assert_close(both, .5 * (moved + reverse))
    torch.testing.assert_close(_apply(now, xy, v, 0, 'forward')[0], now)
    torch.testing.assert_close(_apply(now, xy, v*0, 3, 'reverse')[0], now)


def test_collision_and_clipping_keep_probability_simplex():
    now = _scene()
    now[2, 4, 0, [7, 17]] = torch.tensor([.8, .2])
    now[1, 1, 0, [4, 17]] = torch.tensor([.8, .2])
    now[3, 4, 0, [11, 17]] = torch.tensor([.6, .4])
    v = torch.tensor([[-2., 0.], [.8, 0.], [-.8, 0.]])
    out, stats = _apply(now, tp.sources(now), v, 1, 'forward')
    torch.testing.assert_close(out.sum(-1), torch.ones_like(now[..., 0]))
    assert out.min().item() >= -1.e-6
    torch.testing.assert_close(out[3, 4, 0, [4, 7, 11, 17]], torch.tensor([.2, .2, .6, 0.]))
    np.testing.assert_allclose([stats['debit'], stats['outside'], stats['delivered']], [2.4, .8, .4])


def test_sparse_paths_match_legacy_for_missing_world_and_old_sites():
    rng = torch.Generator().manual_seed(25)
    head = tp.fp.PathHead('flux').eval()
    head.occupancy = tp.fp.PathHead('dual').eval()
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.normal_(generator=rng)
        old, now = [torch.rand(3, 4, 2, 18, generator=rng).half() for _ in range(2)]
        index = torch.randint(-1, 12, (12, 3), generator=rng)
        selected = torch.arange(24)
        target = head.decide(tp.fp.query((old, now), index, selected), 2)
        inputs = tuple(tp.normalized(o) for o in (old, now))
        out = tp.predict(inputs, index, selected, head, 2, {})
        torch.testing.assert_close(out[0], target)


def test_intervention_replaces_world_current_only():
    now = _scene()
    old = now.clone()
    index = torch.arange(81)[:, None].expand(-1, 3).clone()
    selected = torch.arange(162)
    patch = tp.shifted(now, tp.sources(now), torch.tensor([[.8, 0.]]), 1, 'forward')
    head = tp.fp.PathHead('flux').eval()
    head.occupancy = tp.fp.PathHead('dual').eval()
    with torch.no_grad():
        head.occupancy.routes[1, 0] = 1.
        x = tp.fp.query((old, now), index, selected)
        reference = x.clone()
        reference[:, 0] = _apply(now, tp.sources(now), torch.tensor([[.8, 0.]]), 1, 'forward')[0].reshape(-1, 18)
        pred = tp.predict((old, now), index, selected, head, 1, {'forward': patch})
        torch.testing.assert_close(pred[0], head.decide(x, 1))
        torch.testing.assert_close(pred[1], head.decide(reference, 1))


def test_conservative_fraction_net_of_static_and_opposing_motion():
    v = torch.tensor([[0., 0.], [.8, 0.], [-1.6, 0.]])
    p = torch.tensor([[.2, .7, .1], [.4, .3, .3], [0., 0., 1.]])
    confidence = tp.confidence(p, v)
    torch.testing.assert_close(confidence, torch.tensor([.4, 0., 1.]))
    now = _scene()
    for mode in ('forward', 'reverse', 'unsigned'):
        index, vals, stats = tp.shifted(now, tp.sources(now), v[1:2], 1, mode, confidence[:1])
        np.testing.assert_allclose(stats['debit'], .32, atol=1.e-6)
        torch.testing.assert_close(vals[index[40], 0, [4, 17]], torch.tensor([.48, .52]))


def test_coverage_counts_added_false_positives_separately():
    hist = np.zeros((2, 4, 18, 18), dtype=int)
    hist[:, :, 4, 4] = 3
    hist[:, :, 4, 17] = 2
    hist[:, :, 17, 4] = 1
    hist[:, 1, 17, 4] = 4
    frames = [dict(scene='s', step=1), dict(scene='s', step=2)]
    rows = list(tp.coverage(hist, frames, 0, 'partial'))
    row = next(r for r in rows if r['scene'] == 'all' and r['method'] == 'forward'
               and r['step'] == 1 and r['category'] == 4)
    assert [row[k] for k in ('tp', 'fp', 'gt', 'predicted')] == [3, 4, 5, 7]


def test_sparse_rescoring_matches_all_voxels():
    visible = torch.tensor([0, 2, 3, 4, 6, 7])
    table = torch.tensor([[-1, 1], [1, 0], [2, 0], [0, 0]])
    lookup = torch.tensor([-1, 0, -1, -1])
    regions = [('id', 4, 'moving', 'target', np.array([6]))]
    selected = tp.recheck(visible, table, {'forward': (lookup, None, None)}, regions, 2)
    assert {2, 3, 6}.issubset(set(selected.tolist()))
    assert set(selected.tolist()).issubset(set(visible.tolist()))
    truth = np.array([4, 7, 7, 4, 7, 7, 4, 7])
    before = np.array([17, 7, 4, 4, 7, 7, 4, 7])
    after = before.copy()
    after[2:4] = [7, 17]
    full = np.stack([np.bincount(18 * truth[visible] + p[visible], minlength=324).reshape(18, 18)
                     for p in (before, after)])
    got = tp.confusion(truth[selected], np.stack([before[selected], after[selected]]), full[0])
    np.testing.assert_array_equal(got, full)


def test_matched_control_delivers_same_mass_including_collisions():
    now = _scene()
    now[2, 4, 0, [7, 17]] = torch.tensor([.8, .2])
    now[1, 1, 0, [4, 17]] = torch.tensor([.8, .2])
    now[3, 4, 0, [11, 17]] = torch.tensor([.6, .4])
    xy = tp.sources(now)
    v = torch.tensor([[-2., 0.], [.8, 0.], [-.8, 0.]])
    weight = torch.ones(3)
    scale = tp.matched_weight(now, xy, v, 1, weight)
    torch.testing.assert_close(scale[:, 0], torch.tensor([0., .25, .25]))
    torch.testing.assert_close(scale, tp.matched_weight(now, xy, -v, 1, weight))
    for mode in ('forward', 'reverse', 'unsigned'):
        _, _, stats = tp.shifted(now, xy, v, 1, mode, scale)
        np.testing.assert_allclose([stats['debit'], stats['outside'], stats['delivered']],
                                   [.4, 0., .4], atol=1.e-6)
