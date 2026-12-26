import torch

from tools.eval.audit_subray_reach import choose, matched, classify


def test_two_depth_and_class_proposals_require_a_distinct_match_for_each_surface():
    p = torch.tensor([[.01,.5,.02,.4,.07],[.01,.5,.33,.14,.02],
                      [.01,.46,.02,.47,.04]]).view(3,5,1,1)
    c = torch.tensor([[.5,.3,.2],[.5,.3,.2],[.5,.3,.2]]).view(3,3,1,1)
    pts = torch.zeros(3,5,1,1,3)
    pts[2,3,0,0,0] = 3.
    grid = {k:(-1.,1.,1.) for k in 'xyz'}
    d,s,ok = choose(p,c,pts,grid)
    assert ok.tolist()==[True,False,False]
    pairs = torch.tensor([[0,3,1,1,0],[0,0,4,0,1],[0,1,3,1,2],[1,1,2,0,1]])
    hit = classify(d,s,ok,pairs,torch.ones(4,dtype=torch.bool))
    assert hit['reachable'].tolist()==[True,False,False,False]
    assert hit['near_reachable'].tolist()==[True,True,False,False]
    assert not matched(torch.tensor([[1,4]]),torch.tensor([0]),torch.tensor([2]),1).any()
