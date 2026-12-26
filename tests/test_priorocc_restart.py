import pytest
import torch
from tools.eval import check_window_restart as restart


def test_replay_cursor_selects_next_full_batch():
    order = [8,2,7,4,9,10,33]
    assert restart.next_batch(order,4,2)==[9,10]
    for cursor,size in [(-1,1),(1,2),(2,0),(6,2)]:
        with pytest.raises(ValueError):
            restart.next_batch(order,cursor,size)


def test_replay_error_checks_tensor_boundaries_and_scale():
    a = [torch.tensor(3.),torch.tensor([4.,0.])]
    b = [torch.tensor(3.),torch.tensor([4.,2.])]
    d = restart.relative(a,b)
    assert d==dict(relative_l2=.4,max_abs=2.)
    for broken in ([v.double() for v in b],b[:1],[b[1],b[0]]):
        with pytest.raises(ValueError):
            restart.relative(a,broken)


def test_snapshot_includes_adam_and_normalization_buffers():
    models = [torch.nn.BatchNorm1d(2) for _ in range(3)]
    params = [p for m in models for p in m.parameters()]
    opt = torch.optim.AdamW(params)
    sum(m(torch.randn(5,2)).square().mean() for m in models).backward()
    opt.step()
    state = restart.state((*models,opt,params))
    assert len(state['running'])==9
    for k in ('parameters','exp_avg','exp_avg_sq','step'):
        assert len(state[k])==len(params)
    assert all(v.item()==1 for v in state['step'])
