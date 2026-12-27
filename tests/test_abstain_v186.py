import pytest
import torch
from tools.eval import abstain_v186 as a


def test_selective_semantic_abstention_is_matched_per_pixel_and_class():
    torch.manual_seed(186)
    q = torch.randn(9,17,dtype=torch.double).softmax(1)
    p = torch.rand(9,dtype=torch.double)
    ids = torch.tensor([0,1,0,0,1,1,3,1,4])
    marked = torch.tensor([1,1,0,1,0,1,1,0,0],dtype=torch.bool)
    clear,equal,error = a.withhold(q,p,ids,5,marked)
    assert error<1.e-14
    assert (clear[marked]==0).all() and (clear[~marked]==q[~marked]).all()
    torch.testing.assert_close(a.totals(clear*p[:,None],ids,5),a.totals(equal*p[:,None],ids,5))
    assert (equal[ids==3]==0).all() and (equal[ids==4]==q[ids==4]).all()
    assert (equal>=0).all() and (equal<=q).all() and not torch.equal(equal,clear)


def test_unknown_is_distinct_from_empty_and_far_has_no_neighbour():
    grid = torch.full((200,200,16),17,dtype=torch.uint8)
    grid[0,0,0] = 4
    visible = torch.ones_like(grid,dtype=torch.bool)
    visible[0,0,5] = False
    x = a.Intervention(grid,visible)
    xyz = torch.tensor([[-39.8,-39.8,z] for z in (-.8,-.4,0.,1.2)])
    args = torch.full((4,17),1/17.),torch.full((4,),.2),torch.zeros(4,dtype=torch.long),1,torch.arange(4),xyz
    assert x.at_sites(*args) is args[0]
    assert x.info['free']==pytest.approx(.4) and x.info['far']==pytest.approx(.2)
    x.mode = 'far'
    assert (x.at_sites(*args).sum(1)>0).tolist()==[True,True,False,True]
    x.mode = 'clear'
    assert (x.at_sites(*args).sum(1)>0).tolist()==[True,False,False,True]


def test_pick_is_unchanged_by_external_scene_length():
    assert a.pick(['a']*10+['b']*12,list(range(22)),2)==[2,7,13,19]
    with pytest.raises(ValueError):
        a.pick(['a'],[0],2)
