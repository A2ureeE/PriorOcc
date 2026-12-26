import torch

from tools.eval import audit_student_marginals as audit


def test_integrated_conditional_gain_separates_marginal_and_mixed_pixels():
    p = torch.tensor([[.5, .5], [.8, .2], [.25, .75]])
    q = torch.tensor([[[.9,.1],[.1,.9]], [[1.,0.],[1.,0.]], [[0.,1.],[0.,1.]]])
    prior = torch.tensor([[.8,.2], [1.,0.], [0.,1.]])
    integrated = (p[:,:,None]*q).sum(1)
    d = torch.tensor([[0,0,1],[1,1,1]])
    c = torch.tensor([[0,0,-1],[1,0,-1]])
    keys, r = audit.statistics((p,p,prior,q,integrated), d, c)
    totals = dict(zip(keys,r.sum((0,1)).float()))
    torch.testing.assert_close(r[:,:,0],torch.tensor([[2.,0.],[1.,1.]],dtype=r.dtype))
    assert totals['visual_hits']==3 and totals['conditional_hits']==4
    torch.testing.assert_close(totals['gain_class_given_depth'],2*torch.tensor(1.8).log())
    torch.testing.assert_close(totals['visual_tv'],torch.tensor(.6))
    assert totals['gain_depth']==totals['depth_tv']==0
    torch.testing.assert_close(totals['joint_nll'],totals['conditional_nll']+totals['depth_nll'])


def test_full_ray_camera_layout_and_depth_control():
    torch.manual_seed(21)
    model = audit.bench.pv7.DensityRatioLifter(6,17,5,2)
    with torch.no_grad():
        model.v_head.weight.normal_()
    logits, feat = torch.randn(2,5,2,3), torch.randn(2,6,2,3)
    p0, p, prior, q, integrated = audit.ray_distributions(model,logits,feat)
    assert q.shape==(12,5,17) and not torch.allclose(p,p0)
    torch.testing.assert_close(integrated,prior)
    torch.testing.assert_close(p0[9],logits.softmax(1)[1,:,1,0])
    model.locked = True
    _, fixed, _, same, drifted = audit.ray_distributions(model,logits,feat)
    torch.testing.assert_close(fixed,p0)
    torch.testing.assert_close(same,q)
    assert not torch.allclose(drifted,prior)
