import numpy as np
import torch

from tools.eval import forecast_paths as fp


def test_joint_small_classes_use_complete_union_with_free_space():
    from tools.eval.report_priorocc_joint import detail
    cm = np.zeros((18,18),dtype=int)
    cm[2,2],cm[2,17],cm[17,2],cm[2,6] = 2,3,2,1
    cm[6,6],cm[8,8],cm[8,11] = 1,1,3
    assert detail(cm)==dict(bicycle=25.,motorcycle=50.,cone=25.,sidewalk=0.)


def test_registered_and_local_hypotheses_are_paired_at_the_same_source():
    # Ego moved forward by two cells. At future coordinate 3 the static
    # hypothesis consults current 5 and past 7; co-motion uses 3 and 3.
    delta = np.eye(4)
    delta[0, 3] = -0.8
    xyz = torch.arange(12).reshape(12,1,1,1).float()+1
    obs = (xyz+20,xyz)
    table = fp.indices(delta,1,12,1,'cpu')
    x = fp.query(obs,table,torch.tensor([3,9,11]))
    assert x[...,0].tolist() == [[6,28,4,24,26,26],[12,0,10,30,32,32],[0,0,12,32,0,0]]
    assert torch.equal(fp.query(obs,table)[[3,9,11]],x)


def test_no_history_does_not_create_motion_or_invent_empty_space():
    head = fp.PathHead('contrast')
    with torch.no_grad():
        head.routes.normal_()
        head.agreement.normal_()
    p = torch.randn(7,18).softmax(-1)
    x = torch.stack([p,p*0,p,p*0,p*0,p*0],1)
    torch.testing.assert_close(p,head(x,0))
    x[:,0] = 0
    torch.testing.assert_close(p,head(x,3))
    for k in range(5):
        torch.testing.assert_close(p,head(p[:,None].expand(-1,6,-1),k))


def test_contrast_disambiguates_world_and_camera_relative_motion():
    # With equal support for both classes, only contradictory past
    # observations at the same origin are informative.
    x = torch.zeros(2,6,18)
    x[:,0:2,4] = 1
    x[:,2:4,10] = 1
    x[0,4,17] = x[0,5,10] = 1
    x[1,4,4] = x[1,5,17] = 1
    head = fp.PathHead('contrast')
    with torch.no_grad():
        head.agreement.fill_(1.)
    pred = head(x,2)
    assert pred.argmax(1).tolist()==[4,10]
    assert torch.allclose(pred.sum(-1),torch.ones(2))
    flat = fp.PathHead('dual')(x,2)
    assert torch.equal(flat[0],flat[1])
    # The two examples above are mirror images, so their route gradients cancel.
    loss = fp.tr.objective(pred[:1],torch.tensor([4]))
    loss.backward()
    for p in head.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_time_reversal_changes_directional_evidence_but_not_absolute_difference():
    x = torch.zeros(1,6,18)
    x[:,[0,2],4] = 1
    x[:,[1,3],17] = 1
    reverse = x[:,[1,0,3,2,4,5]]
    for mode in ('unsigned','flux'):
        head = fp.PathHead(mode)
        with torch.no_grad():
            head.agreement.fill_(.25)
            if mode=='flux':
                head.direction.fill_(1.)
        a,b = head(x,3),head(reverse,3)
        if mode=='unsigned':
            torch.testing.assert_close(a,b)
        else:
            assert a[0,4] > b[0,4] and a[0,17] < b[0,17]
            fp.tr.objective(a,torch.tensor([4])).backward()
            assert head.direction.grad.abs().sum()>0
        torch.testing.assert_close(a,fp.PathHead.restore(mode,head.record())(x,3))
        # Isolated current evidence is not evidence of arrival.
        x0 = x.clone()
        x0[:,[1,3]]=0
        torch.testing.assert_close(head(x0,3),x0[:,0])


@torch.no_grad()
def test_fused_path_votes_are_consistent_with_reference():
    import pytest
    if not torch.cuda.is_available():
        pytest.skip('Requires CUDA')
    pytest.importorskip('triton')
    from tools.eval import path_kernel as fast
    torch.manual_seed(103)
    pose = np.eye(4)
    pose[:2,3] = [-2.5,1.4]
    c,s = np.cos(.27),np.sin(.27)
    pose[:2,:2] = [[c,-s],[s,c]]
    obs = tuple(torch.randn(19,21,5,18,device='cuda').softmax(-1).half() for _ in range(2))
    for mode in fp.METHODS+fp.FIXED:
        if mode in fp.FIXED:
            data = dict(occupancy=fp.PathHead('dual').record(),semantic=fp.PathHead(mode[6:]).record())
            head = fp.PathHead.restore(mode,data).cuda()
            head.occupancy.routes.normal_()
            head.occupancy.bias.normal_()
        else:
            head = fp.PathHead(mode).cuda()
        head.routes.normal_()
        head.bias.normal_()
        if head.agreement.requires_grad:
            head.agreement.normal_()
        if head.direction.requires_grad:
            head.direction.normal_()
        for first in (True,False):
            frames = (torch.zeros_like(obs[0]),obs[1]) if first else obs
            inputs = obs
            if mode in fp.VISIBILITY_METHODS:
                vis = torch.rand(19,21,5,2,device='cuda').half().float()
                inputs = (*obs,vis)
                frames = (*frames,vis)
            actual = fast.predict(inputs,pose,fast.prepare(head),first=first)
            if mode in fp.FIXED:
                baseline = fast.predict(obs,pose,fast.prepare(head.occupancy),first=first)
                assert torch.equal(actual==17,baseline==17)
            for k in range(5):
                p = head(fp.query(frames,fp.indices(pose,k,19,21,'cuda')),k)
                winner = actual[k].long().reshape(-1,1)
                if mode in fp.FIXED:
                    p = p[:,:17].masked_fill(winner==17,0.)
                    winner = winner.clamp_max(16)
                assert (p.max(1).values-p.gather(1,winner).flatten()).max() < 1e-6


def test_fixed_occupancy_preserves_mask_even_if_temporal_semantics_predict_free():
    head = fp.PathHead.restore('fixed_flux',dict(occupancy=fp.PathHead('dual').record(),
                                                semantic=fp.PathHead('flux').record()))
    x = torch.zeros(2,6,18)
    x[0,:,7] = .8
    x[0,:,17] = .2
    x[1,:,7] = .2
    x[1,:,17] = .8
    with torch.no_grad():
        head.bias[17] = 5.
    assert head(x,1).argmax(1).tolist()==[17,17]
    assert head.decide(x,1).tolist()==[7,17]


def test_binary_audit_checks_all_voxels_but_correction_counts_only_visible_targets():
    from tools.eval.audit_fixed_paths import compare
    base = np.array([4, 4, 4, 4, 4, 17, 17])
    candidate = np.array([7, 7, 7, 7, 4, 4, 7])
    gt = np.array([7, 4, 17, 3, 4, 4, 255])
    mask = np.array([1, 1, 1, 1, 1, 0, 1])
    assert compare(base, candidate, gt, mask) == dict(
        voxels=7, mask_flips=2, visible=5, changed=4, fixed=1, harmed=1, on_free=1)
