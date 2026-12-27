"""Continuous evidence, including unsupported sites and repeated camera votes."""
import pytest
import torch
from tools.eval import dense_v302 as d


def sites(device='cpu',empty=False):
    cell = torch.tensor([0,0,2,2,2],device=device)
    ray = torch.tensor([[7,8,51,52]],device=device).expand(5,-1)+704*torch.arange(5,device=device)[:,None]
    feature = torch.zeros(5,4,7,device=device)
    feature[:,:,0] = torch.tensor([.75,0.,-1.,1.,1.],device=device)[:,None]
    feature[:,:,5:] = torch.tensor([[.5,.5],[-.5,.5],[.5,-.5],[-.5,-.5]],device=device)
    weight = d.task.normalize(cell,(1.-feature[:,:,0])/8.,3)
    s = slice(0,0 if empty else 5)
    return d.task.Points(cell[s],ray[s],weight[s],feature[s],3)


def test_views_preserve_support_and_neutral_missing_vote():
    sample = sites()
    graph = d.pack(sample)
    torch.testing.assert_close(graph.active,torch.tensor([True,False,True]))
    torch.testing.assert_close(graph.depth_mass,torch.tensor([.625/1.625,0.,.5]))
    value = d.evidence(torch.randn(3,17),graph.depth_mass)
    torch.testing.assert_close(value.float().square().sum(1),graph.depth_mass,rtol=.001,atol=.0001)
    assert value[1].count_nonzero()==0 and value[:,17:].count_nonzero()==0
    with pytest.raises(ValueError):
        d.evidence(torch.zeros(3,16),graph.depth_mass)


def test_controls_remove_flip_and_disable():
    x,y = torch.randn(80,256),torch.randn(80,3)
    pupil = d.task.Student('offset')
    a,b,c = [d.variables(pupil,x,y,k) for k in ('normal','flip','remove')]
    torch.testing.assert_close((a+b)/2,c)
    assert torch.equal(c[:,6:],torch.zeros_like(c[:,6:]))
    assert d.variables(d.task.Student('flat'),x,y)[:,1:].count_nonzero()==0
    assert d.variables(d.task.Student('range'),x,y)[:,6:].count_nonzero()==0


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU numerical comparison')
@pytest.mark.parametrize('empty',[True,False])
def test_fused_continuous_logits_match_sparse_torch(empty):
    s = sites('cuda',empty)
    layout = d.pack(s)
    q = torch.randn(4224,8,17,device='cuda')
    torch.testing.assert_close(d.logits(q,layout),d.task.predict(q,s,'offset'),rtol=1.e-5,atol=1.e-6)
    with pytest.raises(ValueError):
        d.logits(q[:100],layout)
