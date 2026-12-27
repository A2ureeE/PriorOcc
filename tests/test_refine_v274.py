import pytest
import torch
from tools.eval import refine_v274 as fine, trace_v245 as original


def observations():
    gen = torch.Generator().manual_seed(274)
    cue = torch.rand((31,17),dtype=torch.float64,generator=gen)
    cue[cue<.4] = 0.
    raw = torch.rand((31,8,17),dtype=torch.float64,generator=gen)
    raw[raw<.7] = 0.
    raw[:,:,7] = 0.
    raw[:,1] = 0.
    raw[1] = 0.
    cue[3] = 0.
    return cue,raw


@pytest.mark.parametrize('method',fine.METHODS)
def test_specific_conservation_and_unknown_categories(method):
    cue,raw = observations()
    cue.requires_grad_()
    raw.requires_grad_()
    result = fine.allocate(cue,raw,method)
    assert result.min()>=0.
    expected = cue.mean(1,keepdims=True).expand_as(cue) if method=='uniform' else cue
    torch.testing.assert_close(result.mean(1),expected)
    torch.testing.assert_close(result[1],expected[1].expand_as(result[1]))
    if method in ('occupied','transport','opposite','uniform','shift'):
        area = raw.sum(2)
        known = area.sum(1)>0.
        target = area[known]*cue[known].sum(1,keepdim=True)/area[known].mean(1,keepdim=True)
        torch.testing.assert_close(result[known].sum(2),target)
    if method=='transport':
        original_mass = raw*fine.ratio(cue.sum(1),raw.sum(2).mean(1)).reshape(-1,1,1)
        same = torch.minimum(original_mass,result).mean(1)
        torch.testing.assert_close(same,torch.minimum(cue,original_mass.mean(1)))
    result.square().mean().backward()
    assert torch.isfinite(cue.grad).all()
    if method!='repeat':
        assert torch.isfinite(raw.grad).all()


def test_supported_rare_class_one_child_and_reversal():
    cue = torch.tensor([[.125,.875]])
    raw = torch.zeros(1,8,2)
    raw[:,0,0] = 1.
    raw[:,1:,1] = 1.
    y = fine.allocate(cue,raw)
    torch.testing.assert_close(y,raw)
    torch.testing.assert_close(fine.allocate(cue,raw,'flip'),raw.flip(1))
    torch.testing.assert_close(fine.allocate(cue,raw,'occupied'),cue[:,None].expand_as(raw))
    assert fine.allocate(cue,raw,'opposite')[0,0,0]==0.
    with pytest.raises(ValueError):
        fine.allocate(cue,raw[:,:-1])


def test_identity_of_xyz_addressing_and_child_order():
    a = torch.arange(8*10*6*3).reshape(8,10,6,3)
    cells = fine.group(a)
    torch.testing.assert_close(fine.volume(cells,a.shape[:3]),a)
    assert cells[0,1,2]==a[0,0,1,2]
    assert cells[0,4,2]==a[1,0,0,2]
    assert cells[1,2,2]==a[0,1,2,2]


def test_repeat_matches_coarse_gather_even_at_masked_slots():
    gen = torch.Generator().manual_seed(941)
    maps = torch.randint(-1,40000,(5,3,40000),generator=gen)
    maps[:,0,0] = maps[:,1,1] = -1
    ids = torch.randint(640000,(5,80),generator=gen)
    ids[:,:2] = torch.tensor([0,17])
    a,b = (torch.rand(80000,20,generator=gen).half() for _ in range(2))
    def dense(x):
        return fine.volume(x[:,None].expand(-1,8,-1),(200,200,16))
    small = original.gather(a,b,maps,ids,2)
    large = fine.gather(dense(a),dense(b),maps,ids)
    torch.testing.assert_close(large,small,rtol=0.,atol=0.)
    # Every child of a coarse cell inherits the same trace in the control.
    plain = torch.rand(4,6,8,18,generator=gen).softmax(-1)
    full = fine.render(plain,a[:24],'repeat')
    torch.testing.assert_close(fine.group(full),a[:24,None].expand(-1,8,-1),rtol=0.,atol=0.)
