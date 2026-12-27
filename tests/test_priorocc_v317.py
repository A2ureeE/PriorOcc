"""The common logit offset of every semantic distribution is a free scalar."""
import torch

from tools.eval import surface_v317 as ray


def test_offset_is_invisible_to_class_normalization():
    torch.manual_seed(317)
    z = torch.randn(30, 17, requires_grad=True)
    coeff = torch.randn(30, 5, 17, requires_grad=True)
    phi = torch.rand((30, 88, 5))
    logits = z[:, None] + phi @ coeff
    mean = ray.shift(z, coeff, phi)
    torch.testing.assert_close(mean, logits.mean(2))
    torch.testing.assert_close(logits.softmax(2), (logits - mean[..., None]).softmax(2))
    p = torch.randn(30, 88).softmax(1)
    target = torch.randint(0, 18, p.shape)
    ray.supervised(z, coeff, phi, p, target).backward()
    # On the last layer this objective can modify only the shared offset.
    for param in (z, coeff):
        assert param.grad.norm() > 0
        torch.testing.assert_close(param.grad, param.grad.mean(-1, keepdim=True).expand_as(param.grad))


def test_budget_and_rejection():
    p = torch.tensor([[.1, .1, .8], [.3, .3, .4], [.5, .25, .25], [0., 1., 0.]])
    valid = torch.tensor([[True, True, False], [True]*3, [False]*3, [True]*3])
    s = torch.tensor([[.4, .7, .3], [.2, .8, .1], [1., 0., 0.], [0., 0., 0.]])
    totals = {}
    for name in ray.MODES:
        q = p * valid * ray.gate(name, p, valid, s)
        assert torch.isfinite(q).all() and q.min() >= 0
        totals[name] = q.sum(-1)
    torch.testing.assert_close(totals['aux'], totals['ordered'])
    torch.testing.assert_close(totals['absolute'], totals['mean'])
    assert (totals['absolute'] <= totals['aux']).all()


def test_ignored_regions_are_not_empty_labels():
    y = torch.tensor([[0, 255, 17], [255, 255, 255]])
    w = ray.weights(torch.ones_like(y).float(), y)
    torch.testing.assert_close(w, torch.tensor([[.5, 0., .5], [0., 0., 0.]]))
