import torch
from tools.eval import layout_v324 as r


def test_parent_and_native_addresses_are_a_permutation():
    a = torch.arange(80000)
    ids = r.children(a)
    torch.testing.assert_close(ids.flatten().sort().values,torch.arange(640000))
    torch.testing.assert_close(r.sensor.model.old.compact(ids,2),a[:,None].expand_as(ids))


def test_every_mode_preserves_all_class_masses_but_uses_position():
    ids = torch.tensor([0,3217,639999])
    p = torch.tensor([.3,.5,.2])
    q = torch.zeros(3,17)
    q[0,0],q[1,1],q[2,2] = .3,.5,.2
    xyz = r.sensor.center(ids)
    rays = r.sensor.Rays(ids,xyz,torch.zeros_like(xyz),p,
                         dict(category=q,independent=q,displaced=q))
    result = {k:f for k,_,f in r.expand(rays,True)}
    assert tuple(result)==r.MODES
    assert torch.all(result['category'][0,0,0]>result['category'][0,7,0])
    assert result['category'][0,0,1]<result['category'][0,7,1]
    assert result['reverse'][0,0,1]>result['reverse'][0,7,1]
    torch.testing.assert_close(result['category'],result['atoms'])
    torch.testing.assert_close(result['discrete'][0,0,0],p[0]*8)
    for f in result.values():
        torch.testing.assert_close(f.mean(1)[0],q[0]+q[1])
        torch.testing.assert_close(f.mean(1)[1],q[2])


def test_multimodal_class_reveals_information_lost_in_a_centroid():
    ids = torch.tensor([0,3217])
    p = torch.tensor([.5,.5])
    q = torch.zeros(2,17)
    q[:,0] = p
    xyz = r.sensor.center(ids)
    rays = r.sensor.Rays(ids,xyz,torch.zeros_like(xyz),p,
                         dict(category=q,independent=q,displaced=q))
    result = {k:f for k,_,f in r.expand(rays,True)}
    torch.testing.assert_close(result['category'][0,:,0],torch.ones(8),atol=1.e-5,rtol=1.e-5)
    assert result['atoms'][0,0,0]>result['atoms'][0,3,0]
    torch.testing.assert_close(r.factors(torch.zeros(3)),torch.ones(8))
    torch.testing.assert_close(r.factors(torch.ones(3)),torch.tensor([0.,0.,0.,0.,0.,0.,0.,8.]))
