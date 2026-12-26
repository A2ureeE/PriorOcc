import pytest
import torch
from tools.eval import bench_priorocc_window as w

b = w.bench


def test_conditional_gradient_on_mixed_and_empty_cells():
    # Empty, single, mixed, disjoint, no teacher.
    x = torch.zeros(1, 3, 1, 5, requires_grad=True)
    s = torch.tensor([[0.,1, .5,.5,.5], [0,0,.5,.5,.5], [0,0,0,0,0]]).view_as(x)
    q = torch.tensor([[1.,0,.1,0,0], [0,1,.5,0,0], [0,0,.4,1,0]]).view_as(x)
    s.requires_grad_()
    q.requires_grad_()
    for mode in ('add','fill','correct'):
        x.grad = None
        loss = b.pv7.teacher_loss(x, s, q, mode)
        loss.backward()
        assert q.grad is None and s.grad is None
        g = x.grad.flatten(0,2)
        assert torch.allclose(g[:,0], torch.tensor([-2.,1.,1.])/12)
        assert torch.count_nonzero(g[:,4]) == 0
        if mode == 'add':
            assert torch.allclose(g[:,:4], (1/3-q.reshape(3,5)[:,:4])/4)
        else:
            assert torch.count_nonzero(g[:,[1,3]]) == 0
            expected = [.05,-.05,0] if mode=='correct' else [0.,0.,0.]
            assert torch.allclose(g[:,2], torch.tensor(expected))


@pytest.mark.parametrize('mode', ['add', 'fill', 'correct'])
def test_missing_and_rescaled_teacher(mode):
    x = torch.randn(2,17,4,5,requires_grad=True)
    s = torch.zeros_like(x)
    loss = b.pv7.teacher_loss(x,s,s,mode)
    loss.backward()
    assert loss == 0 and not x.grad.any()
    q = torch.rand_like(x)
    assert torch.allclose(b.pv7.teacher_loss(x,s,q,mode), b.pv7.teacher_loss(x,s,5*q,mode))


@pytest.mark.parametrize('model', b.V9_TEACHER)
def test_window_has_only_current_train_labels(model):
    from types import SimpleNamespace
    pack = dict(segs=torch.ones(2,6,17,16,44), scenes=['x','x'])
    net = SimpleNamespace(variant=model, student=True, requires_prior=False)
    w.prepare_cache(pack, model)
    assert w.semantic_batch(net, pack, [1], -1, 'cpu') == (None, None, (), 0)
    prior, labels, _, size = w.semantic_batch(net, pack, [1], 0, 'cpu')
    assert prior is None and size == labels.numel()*4 and not labels[:,8:10].any()
    assert torch.allclose(labels.sum(1), torch.ones(6,16,44))
    assert w.semantic_protocol(model)['model_input'] == 'rgb'
    assert w.semantic_protocol(model)['classification_target'] == 'visible_surface'
    with pytest.raises(ValueError):
        w.prepare_cache({'scenes':['x']}, model)
