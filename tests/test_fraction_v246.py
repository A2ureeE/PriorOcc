import numpy as np
import torch
from tools.eval import fraction_v246 as f


def test_four_taps_recover_translation_and_boundaries():
    shift = np.eye(3)
    shift[:2,2] = [.2,-.1]
    n,i,w = f.stencil([np.eye(3),shift])
    torch.testing.assert_close(n[0],torch.arange(40000))
    torch.testing.assert_close(w[0,:,0],torch.ones(40000))
    s = 81*200+102
    torch.testing.assert_close(w[1,s],torch.tensor([.375,.125,.375,.125]))
    torch.testing.assert_close(i[1,s],torch.tensor([s-200,s-199,s,s+1]))
    far = np.eye(3)
    far[:2,2] = [.4,0.]
    n,i,w = f.stencil([far,far])
    assert (n[:,:200]<0).all() and w[:,:200].count_nonzero()==0
    torch.testing.assert_close(w[:,200:].sum(-1),torch.ones(2,39800))


def test_conditional_and_linear_match_occupied_mass_and_reset_history():
    tr = np.eye(3)
    tr[1,2] = -.2
    st = f.stencil([tr,tr])
    field = torch.randn(400,16,18).softmax(-1)
    ids = torch.arange(0,180)
    out = dict(zip(f.MODES,f.distributions(field,None,st,ids)))
    for v in out.values():
        assert (v[:,[1,3]]==0).all()
        torch.testing.assert_close(v[:,0].sum(-1),torch.ones_like(ids).float())
        torch.testing.assert_close(v[:,2],field.view(-1,18)[ids])
    torch.testing.assert_close(out['linear'][:,0,17],out['conditional'][:,0,17])
    torch.testing.assert_close(out['linear'][:,0],.5*(field.view(-1,18)[ids]+field.view(-1,18)[ids+16]))
    torch.testing.assert_close(out['past'],out['nearest'])
    torch.testing.assert_close(out['current'],out['linear'])


def test_pose_identity_and_query_subsets():
    st = f.stencil([np.eye(3)]*2)
    field = torch.randn(400,16,18).softmax(-1)
    ids = torch.arange(0,48)
    all_points = list(f.distributions(field,field,st,ids))
    part = list(f.distributions(field,field,st,ids[::2]))
    for a,b in zip(all_points,part):
        torch.testing.assert_close(a[::2],b)
        torch.testing.assert_close(a,all_points[0])
