import torch
from tools.eval.roles_v243 import labels, roles, MODES, histogram


def test_no_bias_identity_and_sum():
    scores = torch.rand(256,17,generator=torch.Generator().manual_seed(3))
    out = dict(zip(MODES,labels(scores,torch.zeros(17),scores)))
    for mode in ('raw','winner','norm','average','partial'):
        torch.testing.assert_close(out[mode],out['fitted'])
    for mode in ('occupancy','calibrated_sum'):
        torch.testing.assert_close(out[mode],out['sum'])


def test_uniform_group_multiplier_is_cancelled_in_norm():
    scores = torch.rand(256,17,generator=torch.Generator().manual_seed(4))
    bias = torch.where(roles('cpu'),2.,-2.)
    pred = dict(zip(MODES,labels(scores*bias.exp(),bias,scores)))
    torch.testing.assert_close(pred['raw'],pred['norm'])
    torch.testing.assert_close(pred['winner'],pred['norm'])
    torch.testing.assert_close(pred['fitted'],pred['average'])
    assert (pred['norm']!=pred['fitted']).any()


def test_sparse_is_equivalent_to_dense_at_any_mask():
    ids = torch.tensor([1,3,6,7])
    target = torch.tensor([17,7,4,1,255,17,2,255,11])
    visible = torch.tensor([1,1,0,0,1,1,1,1,1],dtype=torch.bool)
    p = torch.tensor([[2,5,2,2],[7,4,9,9]])
    h = histogram(p,ids,target,visible)
    for j,row in enumerate(p):
        dense = torch.full_like(target,17)
        dense[ids] = row
        a = (target*18+dense)[visible&(target<18)]
        torch.testing.assert_close(h[j].long(),torch.bincount(a,minlength=324).view(18,18))
