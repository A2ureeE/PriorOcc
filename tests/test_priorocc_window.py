import pytest
import torch
from tools.eval import bench_priorocc_window as w

bench = w.bench


def test_paired_batch_and_separate_scenes_agree_and_have_local_gradients(monkeypatch):
    torch.manual_seed(123)
    grid = dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4))
    monkeypatch.setattr(bench,'GRID_CFG',grid)
    student = bench.RealV7BenchModel('Real_v8_pair', torch.randn(152,256,1,1)*.02, torch.zeros(152))
    student.eval()
    feat = torch.randn(8,256,3,4,requires_grad=True)
    xyz = torch.rand(8,88,3,4,3)*2
    xyz[4:6] += 12  # third scene has an empty frustum
    y, d, _, _ = student.forward_frame(feat, None, xyz, batch_size=4)
    singles = [student.forward_frame(x, None, p) for x,p in zip(feat.chunk(4), xyz.chunk(4))]
    assert y.shape == (4,8,8,16,18)
    torch.testing.assert_close(y,torch.cat([s[0] for s in singles]),rtol=1e-4,atol=2e-5)
    torch.testing.assert_close(d,torch.cat([s[1] for s in singles]))
    y[3].square().mean().backward()
    assert feat.grad[:6].count_nonzero()==0 and feat.grad[6:].abs().sum()>0
    with pytest.raises(ValueError):
        student.forward_frame(feat,None,xyz,batch_size=3)


def test_first_hit_soft_labels_keep_independent_camera_batches():
    grid = dict(x=(0.,2.,1.),y=(0.,2.,1.),z=(0.,1.,1.))
    pts = torch.zeros(4,2,2,2,3)
    pts[...,0] = torch.tensor([1.,3.])
    pts[:,1,:,:,1] = 1.
    gt = torch.tensor([[7,17,17,15],[4,17,17,3]]).view(2,2,2,1)
    visible = torch.ones_like(gt,dtype=torch.bool)
    q, pairs = bench.surface.surface_targets(pts,gt,visible,grid)
    independent = [bench.surface.surface_targets(p,g,v,grid)
                   for p,g,v in zip(pts.chunk(2),gt,visible)]
    torch.testing.assert_close(q, torch.cat([r[0] for r in independent]))
    assert not q[:2,4].any() and not q[2:,7].any()
    assert q[0,7,0,0]==.5 and q[2,4,0,0]==.5
    assert (pairs[pairs[:,0]<8,3:]==torch.tensor([7,15])).all()
    assert (pairs[pairs[:,0]>=8,3:]==torch.tensor([4,3])).all()
    q0,p0 = bench.surface.surface_targets(pts,gt,~visible,grid)
    assert q0.count_nonzero()==0 and len(p0)==0


def test_temporal_sparse_votes_equal_dense_path_and_backpropagate_to_current():
    torch.manual_seed(113)
    logits = torch.randn(4,6,7,2,18,requires_grad=True)
    previous = torch.randn_like(logits)
    maps = torch.randint(-8,42,(4,5,3,42),dtype=torch.int32)
    selected = torch.randint(0,84,(4,5,17))
    votes = w.selected_votes(logits,previous,maps,selected)
    for k in range(5):
        full = torch.cat([w.fp.query((prior.softmax(-1),cur.softmax(-1)),
                                     transforms[k].T.long(), ix[k])[:,:4]
                          for prior,cur,transforms,ix in zip(previous,logits,maps,selected)])
        torch.testing.assert_close(full, votes[k])
    head = w.fp.PathHead('flux')
    loss = w.temporal_loss(head,votes,torch.randint(0,18,selected.shape))
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
    assert head.routes.grad[1:].abs().sum()>0


def test_live_fixed_flux_trains_both_readouts_from_the_same_samples():
    torch.manual_seed(301)
    votes = torch.rand(5,46,4,18,requires_grad=True)
    target = torch.randint(0,18,(2,5,23))
    head = w.fp.PathHead('flux')
    dual = w.fp.PathHead('dual')
    with torch.no_grad():
        dual.routes.normal_()
    separate = (w.temporal_loss(head,votes,target)+w.temporal_loss(dual,votes,target))/2
    head.occupancy = dual
    joint = w.temporal_loss(head,votes,target)
    torch.testing.assert_close(joint,separate)
    joint.backward()
    for m in (head,dual):
        assert m.routes.grad[1:].abs().sum()>0
    assert votes.grad.abs().sum()>0


def test_batched_reprojection_matches_per_scene_losses():
    grid = dict(x=(0.,2.,1.),y=(0.,2.,1.),z=(0.,1.,1.))
    seg = torch.randn(4,17,3,3,requires_grad=True)
    occ = torch.zeros(2,2,2,1,18)
    occ[0,...,3]=5
    occ[1,...,7]=5
    pts = torch.zeros(4,4,3,3,3)
    dp = torch.full((4,4,3,3),.25)
    fn = bench.pv6.ray_project_3d_to_2d_geo_corr_loss
    actual = fn(seg,occ,dp,pts,grid)
    separate = [fn(s,o,d,p,grid) for s,o,d,p in
                zip(seg.chunk(2),occ.chunk(2),dp.chunk(2),pts.chunk(2))]
    torch.testing.assert_close(actual,torch.stack(separate).mean())
    actual.backward()
    assert seg.grad[0,3].sum()<0 and seg.grad[3,7].sum()<0


def test_joint_pillar_training_matches_per_scene_inference_and_recompute():
    torch.manual_seed(17)
    head = w.fp.PathHead('dual')
    head.update = w.ah.Update('pillar_time').eval()
    torch.nn.init.normal_(head.update.head[-1].weight,std=.3)
    old = torch.randn(4,6,7,16,18)
    now = torch.randn_like(old,requires_grad=True)
    maps = torch.randint(-3,42,(4,5,3,42),dtype=torch.int32)
    indices = torch.randint(0,42*16,(4,5,43))
    expected = []
    for h,y,table,ix in zip(old,now,maps,indices):
        x = w.ah.features((h.softmax(-1).half(),y.softmax(-1).half()),table[0,1])
        delta = head.update(x[None])
        source = table[:,0].gather(1,ix//16)
        expected.append(w.ah.select(delta,source[None],ix[None]%16))
    actual = w.pillar_values(head,now,old,maps,indices,True)
    torch.testing.assert_close(actual,torch.cat(expected).transpose(0,1).reshape(5,-1,18))
    direct = w.pillar_values(head,now,old,maps,indices,False)
    grad = torch.autograd.grad(actual[:,3*43:].sum(),now,retain_graph=True)[0]
    torch.testing.assert_close(grad,torch.autograd.grad(direct[:,3*43:].sum(),now)[0])
    assert not grad[:3].any() and grad[3].abs().sum()>0
    votes = w.selected_votes(now,old,maps,indices)
    w.temporal_loss(head,votes,torch.randint(0,18,indices.shape),actual).backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in head.parameters())
    assert head.update.head[-1].weight.grad[w.ah.WIDTH:].abs().sum()>0
