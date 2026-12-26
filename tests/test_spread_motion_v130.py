import numpy as np
import pytest
import torch

from tools.eval import spread_motion_v130 as s


def sample(size=17):
    now = torch.zeros(size, size, 2, 18)
    now[...,17] = 1.
    mid = size//2
    now[mid, mid, 0, 4] = .8
    now[mid, mid, 0, 17] = .2
    now[mid, mid, 1, 7] = .5
    now[mid, mid, 1, 17] = .5
    return now, torch.tensor([[mid, mid]]), torch.tensor([[1.6, 0.]]), torch.tensor([.75])


def dense(now, patch):
    lookup, values, _ = patch
    flat = now.clone().reshape(len(lookup)-1, now.shape[2], 18)
    which = lookup[:-1] >= 0
    flat[which] = values[lookup[:-1][which]]
    return flat.reshape_as(now)


def test_second_moment_is_about_the_estimate_and_handles_singular_mass():
    v = torch.tensor([[0.,0.],[1.,2.],[2.,4.]])
    center = torch.tensor([[0.,0.],[1.,2.],[2.,1.]])
    p = torch.tensor([[1.,0.,0.],[.5,0.,.5],[.25,.5,.25]])
    expected = torch.stack([((v-u).T * w) @ (v-u) for w,u in zip(p, center)])
    width = s.root_moment(p, v, center)
    torch.testing.assert_close(width, width.transpose(1,2))
    torch.testing.assert_close(width @ width, expected)
    assert not torch.count_nonzero(width[0])
    with pytest.raises(ValueError):
        s.root_moment(p*2., v, center)


def test_offsets_grow_only_beyond_half_second_and_preserve_center():
    velocity = torch.tensor([[1.6,0.]])
    root = torch.tensor([[[.8,.4],[.4,1.2]]])
    for k in (1,2,3):
        delta = s.offsets(velocity, root, k)
        center = delta[:,0]
        assert center.tolist() == [[2*k,0]]
        assert torch.equal(delta[:,1]+delta[:,2], 2*center)
        assert torch.equal(delta[:,3]+delta[:,4], 2*center)
        assert (delta[:,1]-center).tolist() == [[2*(k-1), k-1]]
        assert (delta[:,3]-center).tolist() == [[k-1, 3*(k-1)]]


def test_zero_spread_is_the_existing_matched_control_including_overlapping_destinations():
    now, xy, velocity, weight = sample()
    now[12,8] = now[8,8]
    xy = torch.tensor([[8,8],[12,8]])
    velocity = torch.tensor([[1.6,0.],[-1.6,0.]])
    weight = weight.expand(2)
    baseline = s.tp.matched_weight(now, xy, velocity, 1, weight)
    patches, _ = s.controls(now, xy, velocity, weight, torch.eye(2).expand(2,-1,-1), 1)
    for mode in s.m.MODES[1:]:
        expected = dense(now, s.tp.shifted(now, xy, velocity, 1, mode, baseline))
        for shape in s.SHAPES:
            torch.testing.assert_close(dense(now, patches[shape+'_'+mode]), expected)


def test_spread_conserves_class_mass_and_does_not_shift_weighted_centroid():
    now, xy, velocity, weight = sample()
    # One positive and one negative side ray compete with a partially full cell.
    now[13,10,0,17] = .01
    now[13,10,0,11] = .99
    now[2,7,1,17] = .01
    now[2,7,1,11] = .99
    roots = torch.tensor([[[.8,.4],[.4,.8]]])
    patches, diagnostics = s.controls(now, xy, velocity, weight, roots, 2)
    assert diagnostics['admitted'] > 0. and diagnostics['diffused'] > 0.
    assert set(patches) == set(s.ARMS[1:])
    for arm, values in patches.items():
        revised = dense(now, values)
        assert revised.min() >= 0.
        torch.testing.assert_close(revised.sum(-1), torch.ones_like(revised[...,0]))
        torch.testing.assert_close(revised.sum((0,1)), now.sum((0,1)))
        assert revised[8,8,0,4] == pytest.approx(dense(now, patches['point_forward'])[8,8,0,4].item())
    axes = torch.stack(torch.meshgrid(torch.arange(17), torch.arange(17), indexing='ij'), -1).float()
    for sign in ('forward','reverse','unsigned'):
        point = dense(now, patches['point_'+sign])
        spread = dense(now, patches['spread_'+sign])
        residual = torch.einsum('xyzc,xyd->zcd', spread-point, axes)
        torch.testing.assert_close(residual, torch.zeros_like(residual), rtol=0., atol=2.e-6)
    mix = (dense(now, patches['spread_forward'])+dense(now, patches['spread_reverse']))*.5
    torch.testing.assert_close(mix, dense(now, patches['spread_unsigned']))


def test_out_of_bounds_or_zero_movement_refuses_all_arms():
    now, xy, velocity, weight = sample(5)
    for v in (velocity, velocity*0):
        patches, summary = s.controls(now, xy, v, weight, torch.eye(2).unsqueeze(0), 3)
        assert summary['admitted'] == 0.
        for arm in patches.values():
            torch.testing.assert_close(dense(now, arm), now)


def test_one_invalid_symmetric_ray_drops_its_partner_without_moving_the_center():
    now, xy, velocity, weight = sample(11)
    roots = torch.tensor([[[.8,0.],[0.,.8]]])
    patches, result = s.controls(now, xy, velocity, weight, roots, 2)
    # (+4 ± 2, 0) fails one boundary. The other lateral pair fits.
    assert result['admitted'] == pytest.approx(.75*1.3*.75)
    spread = dense(now, patches['spread_forward'])
    assert spread[7,5,0,4] == 0.
    assert spread[9,3,0,4] == spread[9,7,0,4] > 0.


def test_pooled_arms_keep_distinct_sign_and_horizon_counts():
    frames = [dict(scene='scene-0061', fold='A', ego='turn', step=k) for k in (2,3)]
    hist = np.zeros((2, 7, 18, 18), dtype=np.int64)
    edits = np.zeros((2, 2, 7, 4), dtype=np.int64)
    for j in range(2):
        hist[j, :, 4,4] = 10*j + np.arange(7)
        hist[j, :, 4,17] = 30 - hist[j, :, 4,4]
        edits[j, 0, :, 0] = np.arange(7)
    rows = [r for r in s.pool_metrics(hist, frames, edits) if r['scope']=='all' and r['category']==4]
    assert len(rows)==14
    for r in rows:
        assert r['tp']==10*(r['step']-2)+s.ARMS.index(r['mode'])
