import json

import pytest
import torch

from tools.eval import audit_pair_boundaries as audit


def rows(depth, labels):
    d = torch.tensor(depth).view(4, -1)
    y = torch.tensor(labels).view(4, -1)
    return d, y, audit.b.surface.hit_pairs(d, y)


def test_multiset_preserves_duplicates_replacements_and_reversal():
    cpu = rows([1, 1, 2, 2], [4, 4, 7, 7])
    other = rows([1, 1, 2, 3], [4, 4, 7, 7])
    stats, changes = audit.pair_delta(cpu, other)
    assert stats['cpu_pairs'] == stats['other_pairs'] == 4
    assert stats['common_rows'] == stats['replaced_slots'] == len(changes) == 2
    assert stats['cpu_only_rows'] == stats['other_only_rows'] == 2
    assert stats['net_other_minus_cpu'] == 0
    rev = rows([2, 2, 1, 1], [7, 7, 4, 4])
    stats, _ = audit.pair_delta(cpu, rev)
    assert stats['common_rows'] == 0 and stats['common_up_to_reversal'] == 4
    fewer = rows([1, 1, 2, 2], [4, 4, -1, 7])
    stats, _ = audit.pair_delta(cpu, fewer)
    assert stats['removed_slots'] == stats['cpu_only_rows'] == 2
    assert stats['added_slots'] == 0 and stats['net_other_minus_cpu'] == -2
    stats, _ = audit.pair_delta(fewer, cpu)
    assert stats['added_slots'] == stats['other_only_rows'] == 2


@pytest.mark.parametrize('visible,second', [(True, 17), (False, 17), (True, 11)])
def test_localize_earliest_crossed_face_even_if_invisible_or_same_class(visible, second):
    grid = dict(x=(0., 3., 1.), y=(0., 1., 1.), z=(0., 1., 1.))
    gt = torch.tensor([11, second, 7]).view(3, 1, 1)
    mask = torch.ones_like(gt, dtype=torch.bool)
    mask[0] = visible
    left = torch.full((1, 2, 2, 2, 3), .25)
    left[0, 0, 1, 1, 0] = 1. - 1.e-6
    left[0, 1, :, :, 0] = 2.25
    right = left.double()
    right[0, 0, 1, 1, 0] = 1. + 1.e-6
    a, z = (left, gt, mask), (right, gt, mask)
    result = audit.compare_frame(a, z, z, grid)
    json.dumps(result, allow_nan=False)
    assert result['counts']['different_first_sites'] == 4
    assert result['counts']['different_supervised_hits'] == (0 if second == 11 else 4)
    for hit in result['hits']:
        assert hit['trigger_bin'] == 0 and hit['pixel'] == 3
        assert hit['cpu_first'] == [0, 11 if visible else -1]
        assert hit['other_first'] == ([0, 11] if second == 11 else [1, 7])
        assert hit['boundary_distance_um']['x'] == pytest.approx(1.)
        assert {'image_edge', 'ground_class', 'floor_x', 'near_z0'} <= set(hit['tags'])


def test_placeholder_zero_is_not_a_hidden_first_bin():
    grid = dict(x=(0., 2., 1.), y=(0., 1., 1.), z=(0., 1., 1.))
    gt = torch.tensor([4, 17]).view(2, 1, 1)
    mask = torch.zeros_like(gt, dtype=torch.bool)
    pts = torch.full((1, 2, 2, 2, 3), .5)
    pts[:, 1, :, :, 0] = 1.5
    missed = pts.clone()
    missed[:, 0, :, :, 0] = -1.e-6
    a, z = (pts, gt, mask), (missed, gt, mask)
    result = audit.compare_frame(a, z, z, grid)
    counts = result['counts']
    assert not counts['different_raw_hits'] and not counts['different_supervised_hits']
    assert counts['different_first_sites'] == counts['ignored_both'] == result['causes']['grid_edge'] == 16
    assert result['hits'][0]['cpu_first'] == [0, -1]
    assert result['hits'][0]['other_first'] == [-1, -1]
    same = audit.compare_frame(a, a, z, grid)
    assert not same['hits'] and not same['pair_slots']
