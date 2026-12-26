import torch
import pytest

from tools.eval.protocol_v150 import orientation,reflect


def test_each_pair_of_visits_covers_both_directions_per_view():
    for i in range(10):
        for c in range(6):
            flags = [orientation('image_'+str(i),c,1,v) for v in range(6)]
            assert all(flags[j]!=flags[j+1] for j in (0,2,4))


def test_nominal_rays_are_inverted_before_the_prior():
    bits = torch.tensor([i%3==1 for i in range(12)])
    x = torch.arange(704*12,dtype=torch.float32).reshape(12,1,1,704).requires_grad_(True)
    original = x.view(12,1,1,44,16).mean(-1)
    encoded = reflect(x,bits).reshape(12,1,1,44,16).mean(-1)
    aligned = reflect(encoded,bits)
    torch.testing.assert_close(aligned,original,rtol=0,atol=0)
    grad = torch.randn_like(aligned)
    torch.testing.assert_close(torch.autograd.grad(aligned,x,grad)[0],
                               torch.autograd.grad(original,x,grad)[0])
    with pytest.raises(ValueError):
        reflect(x,bits[:6])
