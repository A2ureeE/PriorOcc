import itertools

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from tools.eval import column_v185 as col, structure_v185 as audit


def test_fold_with_bias_and_padding():
    torch.manual_seed(10)
    fpn = nn.Conv2d(5, 10, 3, padding=1).double()
    depth = nn.Conv2d(10, 7, 1).double()
    x = torch.randn(2, 5, 12, 11, dtype=torch.float64)
    merged = F.conv2d(x, *col.fold_depth(fpn, depth), padding=1)
    torch.testing.assert_close(depth(fpn(x)), merged, atol=1.e-13, rtol=0)


def test_visual_pullback_collisions_and_gradients():
    torch.manual_seed(20)
    ctx = torch.randn(2, 7, 3, 2, dtype=torch.float64, requires_grad=True)
    p = torch.rand(11, dtype=torch.float64, requires_grad=True)
    other = torch.randn(1, 5, 3, 4, dtype=torch.float64, requires_grad=True)
    w = torch.randn(3, 12, 1, 1, dtype=torch.float64, requires_grad=True)
    site = torch.tensor([2, 3, 7, 8, 2, 3, 1, 8, 8, 2, 8])
    pix = torch.tensor([0, 1, 11, 10, 9, 8, 1, 0, 7, 8, 9])
    flat = ctx.movedim(1, -1).reshape(-1, 7)
    pooled = ctx.new_zeros((12, 7)).index_add_(0, site, p[:, None]*flat[pix])
    x = torch.cat((pooled.T.reshape(1, 7, 3, 4), other), 1)
    before = F.conv2d(x, w)
    after = col.collapse_visual(ctx, p, site, pix, other, w)
    torch.testing.assert_close(before, after, atol=1.e-12, rtol=0)
    ref, alt = [torch.autograd.grad(k.square().sum(), [w, ctx, p, other]) for k in (before, after)]
    for a, b in zip(ref, alt):
        torch.testing.assert_close(a, b, atol=1.e-11, rtol=0)


def test_weighted_interaction_spectrum_removes_unary_terms():
    torch.manual_seed(31)
    u = torch.randn(10, 7, 2, dtype=torch.float64)
    v = torch.randn(10, 2, 17, dtype=torch.float64)
    p = torch.randn(10, 7, dtype=torch.float64).softmax(1)
    x = u@v
    x = x-(x*p[:, :, None]).sum(1, keepdim=True)
    gold = torch.linalg.svdvals((x-x.mean(2, keepdim=True))*p[:, :, None].sqrt()).square()
    for du, dv in ((0, 0), (3., -2.)):
        energy = col.interaction_spectrum(u+du, v+dv, p)
        torch.testing.assert_close(energy, gold[:, :2], rtol=1.e-12, atol=1.e-10)


@pytest.mark.parametrize('mode', col.MODES)
def test_vertical_partition_retains_both_margins(mode):
    torch.manual_seed(8)
    p = torch.randn(21, 16, 18, dtype=torch.float64).softmax(2)
    p[0, :7] = F.one_hot(torch.tensor(17), 18)
    code = col.encode(p, mode)
    q = col.decode(code, torch.arange(p.numel()//18)).view_as(p)
    torch.testing.assert_close(p.sum(1), q.sum(1))
    torch.testing.assert_close(p[:, :, 17], q[:, :, 17])
    assert not col.decode(code, torch.tensor([-5])).count_nonzero()
    gold = col.distortion(p, col.encode(p, 'lower4'))['bits']
    best = col.distortion(p, col.encode(p, 'adaptive2'))['bits']
    assert best <= gold+1.e-10


def test_adaptive_cut_recovers_two_objects_but_loses_an_alternation():
    p = torch.zeros(2, 16, 18)
    p[0, :5, 4], p[0, 5:, 9] = 1., 1.
    p[1, ::2, 4], p[1, 1::2, 9] = 1., 1.
    code = col.encode(p, 'adaptive2')
    assert code.cut[0, 0] == 5
    q = col.decode(code, torch.arange(32)).view_as(p)
    assert torch.equal(q[0], p[0]) and not torch.equal(q[1], p[1])
    compact = col.select_classes(p, 'peak2')
    assert torch.equal(col.intervals(compact, torch.arange(32))[-1].view_as(p), p)


def test_interval_refuses_unseen_class_winner_and_exact_tie():
    head = audit.train.fp.PathHead('flux')
    head.occupancy = audit.train.fp.PathHead('dual')
    with torch.no_grad():
        head.bias[16] = 4.
    p = torch.zeros(1, 16, 18)
    p[0, :, [3, 5, 16]] = torch.tensor([.6, .3, .1])
    p[0, 1, :] = 0.
    p[0, 1, [3, 17]] = .5
    code = col.select_classes(p, 'peak2')
    lo, hi, free, _ = col.intervals(code, torch.tensor([0, 1]))
    decision = col.certify(head, 0, lo[:, None].expand(-1, 4, -1),
                           hi[:, None].expand(-1, 4, -1), free[:, None].expand(-1, 4),
                           torch.ones((2, 4), dtype=torch.bool))
    assert decision.tolist() == [-1, -1]


@pytest.mark.parametrize('mode', col.CHOICES)
def test_certificate_all_source_masks_and_both_change_signs(mode):
    torch.manual_seed(46)
    head = audit.train.fp.PathHead('flux')
    head.occupancy = audit.train.fp.PathHead('dual')
    with torch.no_grad():
        for p in head.parameters():
            p.normal_(std=.8)
        identity = torch.tensor(list(itertools.product((False, True), repeat=4))).repeat_interleave(70, 0)
        field = (torch.randn(94, 16, 18)*2.5).softmax(-1)
        code = col.select_classes(field, mode)
        ids = torch.randint(0, 94*16, identity.shape).masked_fill(~identity, -1)
        raw = field.view(-1, 18)[ids]*identity[:, :, None]
        results = [col.intervals(code, i) for i in ids.T]
        lo, hi, free, prob = [torch.stack(t, 1) for t in zip(*results)]
        torch.testing.assert_close(prob.sum(-1), identity.float())
        assert (lo <= raw[:, :, :17]+1.e-6).all() and (hi+1.e-6 >= raw[:, :, :17]).all()
        total = 0
        for k in range(5):
            original = head.decide(torch.cat((raw, raw[:, :2]), 1), k)
            labels = col.certify(head, k, lo, hi, free, identity)
            known = labels >= 0
            assert torch.equal(labels[known], original[known])
            total += int(known.sum())
            early = col.safe_free(col.margin(raw, head.occupancy.bias), head.occupancy.routes[k])
            assert not (early & (original != 17)).any()
        assert total > 0


def test_selector_never_reuses_out_of_range_blocks():
    x = audit.blocks(17)
    assert torch.equal(x, audit.blocks(17)) and not torch.equal(x, audit.blocks(18))
    assert x.min() >= 0 and x.max() < 640000
    assert len(x.unique()) == audit.N_BLOCKS*audit.BLOCK
    assert (x.view(-1, audit.BLOCK).diff(dim=1) == 1).all()
