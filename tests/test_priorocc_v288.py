"""Independent small exact references for the ray budgets and border accounting."""
import numpy as np
import torch
from scipy.optimize import linprog
from tools.eval import limit_v288 as limit, compare_v287 as replay


def test_class_and_binary_bounds_against_linear_programs():
    g = torch.Generator().manual_seed(288)
    p = torch.rand(5,6,dtype=torch.float64,generator=g).softmax(1)
    z = torch.randn(5,17,dtype=torch.float64,generator=g)
    a = torch.randn(5,6,dtype=torch.float64,generator=g)
    valid = torch.ones_like(p,dtype=torch.bool)
    valid[-1] = False
    y = torch.tensor([[0,1,4,15,6,7],[11,255,12,11,13,14],[4,4,4,4,4,4],
                      [9,9,6,2,6,10],[255]*6],dtype=torch.uint8)
    plan,cases = limit.allocate(p,valid,z,a)
    scores,_ = limit.measure(plan,cases,y)
    for j in range(len(y)):
        m = plan.mass[j].numpy()
        q = plan.classes[j].numpy()
        matches = (np.arange(17)[None,:]==y[j].numpy()[:,None]).astype(float)
        constraints = np.vstack([np.repeat(np.eye(6),17,axis=1),np.tile(np.eye(17),6)])
        full = linprog(-matches.ravel(),A_eq=constraints,b_eq=np.r_[m,m.sum()*q],method='highs')
        assert full.success
        np.testing.assert_allclose(-full.fun,scores[j,-1],atol=1.e-9)
        pos = np.zeros(17)
        pos[list(limit.ownership.MOVABLE)] = 1
        prior = q@pos
        slope = (matches@(q*pos/prior-q*(1-pos)/(1.-prior)))
        const = m@(matches@(q*(1-pos)/(1-prior)))
        partial = linprog(-slope,A_eq=np.ones((1,len(m))),b_eq=[prior*m.sum()],
                          bounds=[(0,float(v)) for v in m],method='highs')
        assert partial.success
        np.testing.assert_allclose(const-partial.fun,scores[j,-2],atol=1.e-9)


def test_ordered_assignment_splits_ties_and_zero_mass():
    m = torch.tensor([[.5,.1,.15,.25],[0.,0.,0.,0.]])
    logits = torch.tensor([[1.,3.,3.,0.],[0.,0.,0.,0.]])
    prob = limit.fill(m,torch.tensor([[.175],[0.]]),logits)
    torch.testing.assert_close(prob,torch.tensor([[0.,.1,.075,0.],[0.,0.,0.,0.]]))


def test_mixed_and_single_cells_ignore_invisible_members():
    sites = np.array([0,2,3,4,5,6,7,8,9,8+16])
    truth = np.array([17,4,4,17,7,5,6,11,12,17])
    seen = replay.group(sites,truth)
    np.testing.assert_array_equal(seen,[0,1,1,2,2,3,3,4,4,4])


def test_paired_gain_and_harm_do_not_cancel():
    ids = torch.tensor([0,1,2,3],dtype=torch.int32)
    sample = replay.bank.Score(0,True,None,ids,np.array([4,4,4,4],dtype=np.int32)*18)
    output = torch.zeros((5,200,200,16),dtype=torch.uint8)
    output.flatten()[:4] = torch.tensor([4,3,7,4])
    other = output.clone()
    other.flatten()[:4] = torch.tensor([5,4,6,4])
    score,border,hist = replay.summarize([output,output,other,output],sample)
    np.testing.assert_array_equal(hist[2,1],[3,1,1])
    np.testing.assert_array_equal(score[:,0],border.sum(1))
