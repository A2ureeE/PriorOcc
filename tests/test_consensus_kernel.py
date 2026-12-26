"""The teacher is absent; test only the two geometry and semantic decisions."""
import os

import pytest
import torch

pytest.importorskip('triton')
from tools.eval import consensus_kernel as fused
from tools.eval import path_kernel as ordinary


def test_combine_preserves_the_two_tables_without_aliases():
    x = torch.arange(4*5*94,dtype=torch.float32).reshape(4,5,94)
    a = x[1],2,x[0]
    b = x[3],2,x[2]
    t = fused.combine(a,b)
    assert torch.equal(t,x)
    x.zero_()
    assert t.sum()>0
    with pytest.raises(ValueError):
        fused.combine(a,(b[0],2,None))
    with pytest.raises(ValueError):
        fused.combine(a,(b[0],1,b[2]))


@pytest.mark.parametrize('cold',[False,True])
def test_four_path_vote_on_non_aligned_grid_and_outside_cells(cold):
    if os.environ.get('TRITON_INTERPRET')=='1':
        device = 'cpu'
    elif torch.cuda.is_available():
        device = 'cuda'
    else:
        pytest.skip('Requires CUDA or Triton interpreter')
    rng = torch.Generator().manual_seed(714)
    n,z = 99,3
    def logits(*shape):
        return torch.randn(*shape,generator=rng).to(device)
    now,old = [logits(n,18).softmax(1).half() for _ in range(2)]
    # Include a complete tie. An argmax tie at vacancy favours occupation.
    now[:6].fill_(.5)
    old[:6].fill_(.5)
    par = logits(4,5,94)
    par[:,:,0:4] = par[:,:,0:4].softmax(2)
    par[:,:,40:58] = par[:,:,40:58].exp()
    par[0,:,57] *= 5
    par[2,:,57] *= .25
    par[:,0,40:58] = 1
    maps = torch.randint(-1,n//z,(5,3,n//z),generator=rng,dtype=torch.int32).to(device)
    maps[0,:,:2] = 0
    maps[:,0,3:6] = -1
    maps[:,1,6:9] = -1
    def reference(geometry,semantic):
        output = torch.empty((5,n),device=device,dtype=torch.uint8)
        ordinary._paths[(2,5)](old,now,maps,par[semantic],par[geometry],None,None,output,
                               n,z,64,2,cold,True)
        return output
    ii,ci,cc = reference(0,1),reference(2,1),reference(2,3)
    assert ii[0,0]==ci[0,0]==cc[0,0]==0
    assert torch.any((ii==17)&(ci!=17)&(ci!=cc))
    for agree,skip in [(False,False),(True,False),(True,True)]:
        actual = torch.empty_like(ii)
        fused._vote[(2,5)](old,now,maps,par,actual,n,z,64,cold,agree,skip)
        target = torch.where((ii==17)&(ci==cc),ci,ii) if agree else torch.where(ii==17,ci,ii)
        assert torch.equal(actual,target)
