import torch
from tools.eval import trace_v245 as tr


def test_quantization_matches_xyz_at_all_borders():
    for d in [1,2,4,8]:
        grid = torch.arange(640000//d**3).view(200//d,200//d,16//d)
        for axis in range(3):
            grid = grid.repeat_interleave(d,axis)
        torch.testing.assert_close(tr.compact(torch.arange(640000),d),grid.flatten())


def test_joint_trace_changes_only_the_role_competition():
    p = torch.tensor([[.3,.3,.4],[.1,.9,0.]])
    valid = torch.tensor([[True,True,False],[True,True,False]])
    loc = torch.tensor([[0,32,4433],[0,165,1111]])
    z = torch.zeros(2,17)
    z[1,6] = .7
    a = torch.tensor([[1.,0.,1.],[.1,.8,.9]])
    vals = [tr.reduce(p,valid,loc,z,a,m,2) for m in ('independent','paired','reverse')]
    for v in vals:
        torch.testing.assert_close(v[:,17:],vals[0][:,17:])
        mass = v[:,17].expm1()
        torch.testing.assert_close(v[:,:17].square().sum(1),mass/(1.+mass))
        torch.testing.assert_close((v[:,:17].square()*(1.+mass[:,None])).sum(0),
                                   (z.softmax(1)*(p*valid).sum(1,keepdim=True)).sum(0))
        assert (v[tr.compact(loc[0,2],2)]==0).all()
    assert (vals[1]-vals[-1]).abs().max()>.01


def test_transport_gathers_physical_origins_and_rejects_invalid_history():
    ids = torch.arange(5*128).reshape(5,128)
    maps = torch.arange(40000).expand(5,3,40000).clone()
    maps[:,1] = -1
    maps[2:,0] += 32
    field = torch.randn(10000,20)
    h = tr.gather(field,-field,maps,ids,4)
    assert h[:,:,1].count_nonzero()==0
    torch.testing.assert_close(h[:2,:,0],h[:2,:,2])
    torch.testing.assert_close(h[2:,:,0],field[tr.compact(ids[2:]+32*16,4)])
    torch.testing.assert_close(h[:,:,2],-h[:,:,3])


def test_masked_parameters_are_identifiable_and_prediction_is_neutral_at_init():
    rng = torch.Generator().manual_seed(93)
    field = torch.rand(5,3,4,20,generator=rng)
    logits = torch.randn(5,3,4,18,generator=rng)
    p = logits.softmax(-1)
    p[0,0,1] = 0.
    for m in tr.MODES:
        model = tr.Evidence(m)
        pred = model(p,field)
        torch.testing.assert_close(pred,p)
        (pred*logits).sum().backward()
        g = model.weight.grad
        assert g.isfinite().all() and (g[~model.active.bool()]==0).all()
        assert ((g.abs().sum(1)>0)==model.active.bool()).all()
        with torch.no_grad():
            model.weight.normal_(generator=rng)
            ans = model(p,field)
            assert (ans[0,0,1]==0).all()
            torch.testing.assert_close(ans.sum(-1),p.sum(-1))
