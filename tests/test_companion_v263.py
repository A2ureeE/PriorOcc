import torch
import pytest

from tools.eval import companion_v263 as companion


def sample():
    gen = torch.Generator().manual_seed(45)
    w = torch.randn(40,17,dtype=torch.float64,generator=gen).softmax(1)
    w[0] = 0.
    w[1] = 0.
    w[1,2] = .7
    q = torch.rand(40,6,dtype=w.dtype,generator=gen)
    q[:,3] = 0.
    q = q/q.sum(1,keepdim=True)
    x = torch.randn(40,12,dtype=w.dtype,generator=gen)
    return w,q,x,(2,4,5)


@pytest.mark.parametrize('mode',['coupled','reverse','shuffle'])
def test_joint_on_depth_neighbor_and_class(mode):
    w,q,x,view = sample()
    pair = companion.pair(w,q,x,view,mode)
    m = pair.allocation
    # Direct construction of the full depth by neighbor coupling.
    joint = w[:,:,None]*pair.affinity[:,None]+m.amount[:,:,None]*pair.shift[:,None]
    assert joint.min()>=-1.e-12
    torch.testing.assert_close(joint.sum(2),w)
    torch.testing.assert_close(joint.sum(1),pair.affinity*w.sum(1,keepdim=True))
    all_classes = torch.bmm(joint,pair.conditional)
    torch.testing.assert_close(all_classes.sum(1),m.classes*w.sum(1,keepdim=True))
    i,j = torch.meshgrid(torch.arange(len(w)),torch.arange(w.size(1)),indexing='ij')
    torch.testing.assert_close(m.joint(i,j),all_classes)
    context = x[pair.neighbor]
    centered = context-(context*pair.affinity[:,:,None]).sum(1,keepdim=True)
    visual = w[:,:,None]*x[:,None]+m.amount[:,:,None]*m.vector[:,None]
    torch.testing.assert_close(visual,torch.bmm(joint,centered+x[:,None]))
    torch.testing.assert_close(visual.sum(1),w.sum(1,keepdim=True)*x)


def test_both_prior_and_appearance_controls_match_old_version():
    w,q,x,view = sample()
    a,b,c = (companion.pair(w,q,x,view,mode).allocation for mode in ('coupled','uncoupled','within'))
    orig = companion.d.split(w,q,x,view)
    for left,right in [(a.amount,orig.amount),(a.contrast,orig.contrast),(a.share,orig.share),
                       (b.vector,orig.vector),(a.vector,b.vector+c.vector)]:
        torch.testing.assert_close(left[1:],right[1:])
    blind = companion.pair(w,q,x,view,'blind').allocation
    ref = companion.d.split(w,q,x,view,cue='appearance')
    torch.testing.assert_close(blind.amount,ref.amount)
    torch.testing.assert_close(blind.vector,ref.vector)
    flip = companion.pair(w,q,x,view,'blindflip').allocation
    torch.testing.assert_close(flip.vector,-blind.vector)
    matched = companion.pair(w,q,x,view,'matched').allocation
    eligible = b.vector.norm(dim=1)>1.e-10
    torch.testing.assert_close(matched.vector[eligible].norm(dim=1),a.vector[eligible].norm(dim=1))


def test_one_neighbor_identity_does_not_invent_an_object():
    w,q,x,view = sample()
    pair = companion.pair(w,q,x,(40,1,1))
    assert pair.allocation.vector.abs().max()==0.
    same = companion.pair(w,q,x[:1].expand_as(x),view)
    assert same.allocation.vector.abs().max()==0.
