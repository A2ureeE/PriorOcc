from types import SimpleNamespace
import pytest
import torch
from tools.eval import projection_score_v177 as score, protocol_v177 as protocol


def test_perfect_assignment_and_independence_controls():
    x = torch.tensor([[0,3,0,3]])
    labels = score.distribution(x,torch.tensor([[0,1,0,1]]),4,2,torch.double)
    crossed = labels.flip(2)
    independent = (labels+crossed)/2.
    assert score.components(labels,labels,'cuts_joint')[1].item()==0.
    assert score.components(crossed,labels,'cuts_joint')[1].item()==1.
    assert score.components(crossed,labels,'cuts_marginal')[1].item()==0.
    assert score.components(independent,labels,'cuts_independent')[1].item()==0.
    assert score.components(independent,labels,'cuts_joint')[1].item()==.25
    for arm in score.MODES:
        assert score.components(crossed,labels,arm)[0].item()==0.


def test_kernel_identity_and_distance_order():
    gen = torch.Generator().manual_seed(16)
    def prob():
        return torch.randn(11,20,dtype=torch.double,generator=gen).softmax(1).view(11,5,4)
    p,t = prob(),prob()
    v = torch.arange(5,dtype=torch.double)
    kernel = 1.-(v[:,None]-v).abs()/4.
    expected = torch.einsum('ndc,nlc,dl->n',p-t,p-t,kernel)
    torch.testing.assert_close(score.components(p,t,'cuts_joint')[1],expected)
    label = torch.zeros(1,5,2,dtype=torch.double)
    label[0,0,0] = 1
    for d in range(5):
        a,b = score.components(label.roll(d,1),label,'cuts_joint')
        assert a.item()==b.item()==2*d/4.


def test_repeated_mixed_quadrants_and_mask():
    d = torch.tensor([[1,1,2,99],[9,9,9,9]])
    c = torch.tensor([[0,0,2,-1],[-1,-1,-1,-1]])
    actual = score.distribution(d,c,4,3,torch.double)
    assert actual[0,1,0]==2/3 and actual[0,2,2]==1/3 and actual[1].sum()==0
    with pytest.raises(ValueError):
        score.distribution(d.T,c,4,3,torch.double)


def source():
    gen = torch.Generator().manual_seed(93)
    def given(*shape):
        return torch.randn(*shape,dtype=torch.double,generator=gen,requires_grad=True)
    a = given(3,4,2,2)
    logits = given(3,17,2,2)
    u = given(3*4*2*2,2)
    v = given(3*2*2,2,17)
    gain = given(1)
    d = torch.randint(0,4,(4,12),generator=gen)
    c = torch.randint(0,17,(4,12),generator=gen)
    c[:,2]=-1
    return a,logits,u,v,gain,(d,c)


@pytest.mark.parametrize('mode',score.MODES)
def test_sparse_chunks_exact_dense_and_gradients(mode):
    a,s,u,v,gain,hits = source()
    dp = a.softmax(1)
    pack = s,None,u,v,SimpleNamespace(j_scale=gain)
    got = score.objective(dp,pack,hits,mode,chunk=3)
    rows = []
    for i in range(12):
        if i==2:
            continue
        law = []
        for j in range(4):
            cam,hw = divmod(i,4)
            y,x = divmod(hw,2)
            r = s[cam,:,y,x]+gain*(u[(cam*4+j)*4+hw]@v[i])
            law.append(dp[cam,j,y,x]*r.softmax(0))
        ref = score.distribution(hits[0].T[i:i+1],hits[1].T[i:i+1],4,17,torch.double)
        rows.append(torch.stack(score.components(torch.stack(law)[None],ref,mode))[:,0])
    truth = torch.stack(rows).mean(0)
    torch.testing.assert_close(torch.stack(got),truth)
    params = [a,s,u,v,gain]
    for x,y in zip(torch.autograd.grad(sum(got),params,retain_graph=True),torch.autograd.grad(truth.sum(),params)):
        torch.testing.assert_close(x,y)
        assert torch.isfinite(x).all() and x.norm()>0
    empty = score.objective(dp,pack,(hits[0],torch.full_like(hits[1],-1)),mode)
    assert sum(empty)==0


def test_metadata_has_unique_score():
    mode = 'cuts_joint'
    data = dict(mode=mode,training=[dict(epoch=i,loss_cut_geometry=0.3,loss_cuts_joint=0.2)
                                   for i in range(1,7)],
                epochs=6,model=protocol.views.train.BASE_MODEL,details={'experiment':'v177'},
                use_history=True,temporal_objective='independent')
    core = SimpleNamespace(projector=None)
    protocol.restore(core,data)
    data['training'][0]['loss_cuts_independent']=0.
    with pytest.raises(ValueError):
        protocol.restore(core,data)
