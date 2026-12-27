"""Account for negative windows in the class and occupancy decisions at train time."""
import torch


def decisions(head, data):
    """Two posterior distributions per observed point, with the original four paths."""
    if data.ndim != 5 or data.shape[1] != 5 or data.shape[-2:] != (4, 18):
        raise ValueError('Expected B x 5 times x samples x 4 paths x 18 classes')
    x = data.float()
    x = x / x.sum(-1, keepdim=True).clamp_min(1.e-8)
    p, q, a, b = x.unbind(-2)

    def weigh(law):
        r, s, u, v = law.routes.softmax(-1).T[:, None, :, None, None]
        return p*r + q*s, a*u + b*v

    def probability(score, module):
        y = score * module.bias.exp()
        return y / y.sum(-1, keepdim=True).clamp_min(1.e-10)

    def correct(one, two, path):
        delta = (one - two) * ((one.amax(-1, keepdim=True) > 0) & (two.amax(-1, keepdim=True) > 0))
        k = head.agreement[:, path].index_select(1, head.groups)[None, :, None]
        d = head.direction[:, path].index_select(1, head.groups)[None, :, None]
        return (k * delta.abs() + d * delta).exp()

    world, local = weigh(head)
    score = world*correct(p, q, 0) + local*correct(a, b, 1)
    left, right = weigh(head.occupancy)
    return torch.stack([probability(score, head), probability(left + right, head.occupancy)], 2)


def statistics(pred, labels):
    if pred.shape != (*labels.shape[:2], 2, labels.size(-1), 18) or labels.ndim != 3:
        raise ValueError('Each class prediction needs a registered voxel label')
    y = labels.unsqueeze(2).expand(-1, -1, 2, -1)
    correct = pred.gather(-1, y[..., None]).squeeze(-1)
    shape = (*correct.shape[:-1], 18)
    hits = pred.new_zeros(shape).scatter_add_(-1, y, correct)
    count = pred.new_zeros(shape).scatter_add_(-1, y, torch.ones_like(correct))
    wrong = pred.sum(-2) - hits
    # Empty is supervised by likelihood and by the foreground overlap.
    return -correct.clamp_min(1.e-8).log().mean(), torch.stack([hits, count, wrong], -1)[..., :17, :]


class Overlap:
    def __init__(self, anchors, mode):
        if anchors <= 0 or mode not in ('batch', 'union', 'pooled'):
            raise ValueError('Need a positive number of distinct anchor slots and a known loss')
        self.mode = mode
        self.size = anchors
        self.records = None

    def __call__(self, pred, labels, ids):
        if len(ids) != len(pred) or ids.ndim != 1 or ids.dtype != torch.long:
            raise ValueError('Expected one slot index per clip')
        likelihood, per_clip = statistics(pred, labels)
        local = per_clip.sum(0)
        total = local
        if self.mode != 'batch':
            # The data sampler emits distinct clip indices in every batch.
            if self.records is None:
                self.records = pred.new_zeros((self.size, *local.shape))
                self.seen = pred.new_zeros(self.size)
            with torch.no_grad():
                self.records.index_copy_(0, ids, per_clip.detach())
                self.seen.index_fill_(0, ids, 1.)
                scale = self.seen.sum() / len(ids)
                frozen = self.records.sum(0)
            total = frozen + scale * (local - local.detach())
        h, g, f = total.unbind(-1)
        present = g > 0

        def average(logs, active):
            return (logs * active).sum(-1) / active.sum(-1).clamp_min(1)

        denominator = average((g + f).clamp_min(1.).log(), present)
        if self.mode == 'union':
            # Keep a local hit gradient but express the scalar on the same
            # global scale. This constant shift cannot affect a parameter.
            z = average(local[..., 0].clamp_min(1.e-8).log(), local[..., 1] > 0)
            numerator = average(h.clamp_min(1.e-8).log(), present).detach() + (z - z.detach())
        else:
            numerator = average(h.clamp_min(1.e-8).log(), present)
        return likelihood + (denominator - numerator).mean()
