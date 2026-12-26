import pytest
import torch
from tools.eval import forecast_paths as fp
from tools.eval import paths_v155 as audit


def fixture_head(seed):
    torch.manual_seed(seed)
    m = fp.PathHead('flux')
    m.occupancy = fp.PathHead('dual')
    for p in m.parameters():
        p.data.normal_(std=.3)
    return m.eval()


def test_head_only_exact_swap():
    host, other = fixture_head(0), fixture_head(1)
    pre = {k: v.clone() for k, v in host.state_dict().items()}
    state = {'head.'+k: v for k, v in other.state_dict().items()}
    state['encoder.x'] = torch.ones(3)
    swapped, changed = audit.replace_head(host, state)
    assert len(changed) == 6
    assert all(torch.equal(v, pre[k]) for k, v in host.state_dict().items())
    assert all(torch.equal(v, other.state_dict()[k]) for k, v in swapped.state_dict().items())
    state.pop('head.occupancy.routes')
    with pytest.raises(RuntimeError):
        audit.replace_head(host, state)


def test_incompatible_buffers():
    head = fixture_head(1)
    state = {'head.'+k: v.clone() for k, v in head.state_dict().items()}
    state['head.groups'].add_(1)
    with pytest.raises(ValueError):
        audit.replace_head(head, state)


@torch.inference_mode()
@pytest.mark.parametrize('first', (True, False))
def test_two_heads_match_reference(first):
    heads = {m: fixture_head(n) for n, m in enumerate(('open', 'winner'))}
    now, prev = torch.rand(2, 11, 7, 5, 18).softmax(-1).half()
    if first:
        prev.zero_()
    pair = prev, now
    table = torch.randint(-1, 77, (77, 3))
    sel = torch.randperm(11*7*5)
    votes = fp.query(pair, table, sel)
    for k in range(5):
        actual = audit.readouts(pair, table, sel.numpy(), heads, k)
        for name, head in heads.items():
            assert (actual[name] == head.decide(votes, k).numpy()).all()


def test_history_is_scene_local():
    now = torch.ones(2)
    assert not audit.history(None, now, False).any()
    prev = torch.rand(2)
    assert audit.history(prev, now, True) is prev
    with pytest.raises(ValueError):
        audit.history(prev, now, False)
    with pytest.raises(ValueError):
        audit.history(None, now, True)
