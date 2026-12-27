import torch
import numpy as np
from tools.eval import interpolate_v325 as method


def test_align_identity_and_half_cell():
    i = torch.arange(40000,dtype=torch.int32)
    t = np.eye(4)
    col,w,mask = method.addresses(t,i)
    assert torch.equal(col[:,0],i) and (w[:,0]==1.).all()
    t[0,3] = .2
    col,w,_ = method.addresses(t,i)
    torch.testing.assert_close(col[201],i.new_tensor([1,2,201,202]))
    torch.testing.assert_close(w[201],torch.tensor([.5,0.,.5,0.]))
    assert (col<40000).all() and col.min()>=0


def test_missing_evidence_and_uniform_historical_neighbor():
    torch.manual_seed(325)
    p = torch.rand(13,18).softmax(-1)
    h = torch.rand(13,4,18)
    a = torch.rand(13,4).softmax(-1)
    q = torch.zeros(13,17)
    for mode in ('image','wrong','reverse'):
        torch.testing.assert_close(method.blend(mode,p,h,a,q),method.blend('linear',p,h,a,q))
    h = p[:,None].expand_as(h)
    for mode in method.MODES:
        result = method.blend(mode,p,h,a,torch.rand_like(q).softmax(-1).sqrt())
        torch.testing.assert_close(result,p)


def test_current_image_breaks_spatial_tie_only_when_informative():
    p = torch.zeros(1,18)
    p[:,17] = 1.
    h = p[:,None].repeat(1,4,1)
    h[0,2,17],h[0,2,7] = 0.,1.
    a = torch.tensor([[.5,0.,.5,0.]])
    q = torch.zeros(1,17)
    q[0,7] = .8
    result = {k:method.blend(k,p,h,a,q) for k in method.MODES}
    for value in result.values():
        torch.testing.assert_close(value.sum(1),torch.ones(1))
    assert result['pick'][0,7]>result['image'][0,7]>result['linear'][0,7]>result['reverse'][0,7]
    assert result['space'][0,7] < result['linear'][0,7]
