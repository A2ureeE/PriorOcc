import torch
from tools.eval import mass_v229 as m


def test_aggregate_restore_is_per_frame():
    g = torch.Generator().manual_seed(12)
    xyz = torch.rand(12,8,3,2,3,generator=g)
    xyz[:6,...,2] -= 2.
    p = torch.rand(12,8,3,2,generator=g).softmax(1)
    v = torch.ones(12,8,3,2)
    native = m.space.pool(m.space.locations(xyz),p,v)
    both = m.pool(xyz,p,v,'all_restore',None)
    torch.testing.assert_close(native.sum((2,3)),both.sum((2,3)))
    torch.testing.assert_close(both[1],native[1])
    separate = []
    for i in (0,6):
        sl = slice(i,i+6)
        separate.append(m.pool(xyz[sl],p[sl],v[sl],'all_restore',None))
    torch.testing.assert_close(both,torch.cat(separate))


def test_row_threshold_and_mass_are_independent():
    xyz = torch.full((6,4,16,44,3),-1.5)
    p = torch.tensor([.4,.3,.2,.1])[None,:,None,None].expand(6,4,16,44)
    v = torch.ones(6,1,16,44)
    r = torch.ones(6,16,1)
    assert m.pool(xyz,p,v,'row_other',r).sum()==0
    close = m.pool(xyz,p,v,'row_trim',r)
    torch.testing.assert_close(close,m.quick.project(xyz,p,v,'top2'))
    assert m.pool(xyz,p,v,'row_other',r*0.).sum()>close.sum()
