"""Transfer a train-only 19-category teacher by foreground, support or boundaries."""
from pathlib import Path
import hashlib
import json

import torch
import torch.nn.functional as F

from tools.generate_2d_seg_labels import CITYSCAPES_TO_NUSCENES as TABLE

MODES = ('plain','binary','prob','edge','full','masked','shared')
DYNAMIC = (2,3,4,5,6,7,9,10)  # Can move. This is never an instantaneous motion target.
CITY_MOVABLE = (11,12,13,14,15,17,18)
CITY_STATIC = tuple(range(10))
SHARED = sorted(set(TABLE.values())-{255})


def load(path, indices, paths):
    report = json.loads(Path('experiment_reports/v106_teacher_cache.json').read_text())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=report['cache_sha256'] or report['split']!='fold 5 train only':
        raise ValueError('Unverified teacher cache')
    data = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (list(indices)!=data['train'] or len(indices)!=242 or len(set(indices))!=242 or
            data['tokens']!=[Path(paths[i]).parent.name for i in indices] or
            data['teacher_sha256']!=report['teacher_sha256'] or data['names']!=report['names']):
        raise ValueError('Mismatch between teacher and training tokens')
    for name,dtype in [('soft',torch.float16),('hard',torch.uint8)]:
        if data[name].shape!=(242,6,19,32,88) or data[name].dtype!=dtype:
            raise ValueError('Unexpected Cityscapes teacher tensor')
    return {i:(data['hard'][j],data['soft'][j]) for j,i in enumerate(indices)},digest


def distribution(target):
    q = target.detach().float()
    q = q/q.sum(1,keepdim=True).clamp_min(1.e-8)
    return F.avg_pool2d(q,2)


def group_margin(logits):
    """Coarse movable vs background, leaving individual class labels unspecified.

    Each log group mass has the same derivative for every *member* logit.
    The surrogate has the exact logsumexp value, but keeps the within-group
    differences stationary under a standalone logit-space gradient step.
    Ignore sky and railway vehicles by retaining the remaining absolute mass.
    """
    def group(ids):
        z = logits[:,ids].float()
        avg = z.mean(1)
        return z.logsumexp(1).detach() + (avg-avg.detach())
    positive = group(DYNAMIC)
    negative = group([j for j in range(17) if j not in DYNAMIC])
    return positive-negative


def binary_loss(logits,q):
    pos = q[:,CITY_MOVABLE].sum(1)
    neg = q[:,CITY_STATIC].sum(1)
    margin = group_margin(logits)
    return (pos*F.softplus(-margin) + neg*F.softplus(margin)).mean()


def semantic_loss(logits,q,full=False):
    """Only compare categories supported by the teacher, no implicit negatives on the other five."""
    ratios = torch.stack([q[:,[j for j,c in TABLE.items() if c==i]].sum(1) for i in SHARED],1)
    lp = (logits.float().log_softmax(1)[:,SHARED] if full
          else logits[:,SHARED].float().log_softmax(1))
    return -(ratios*lp).sum(1).mean()


def edge_loss(logits,q):
    """Match local distribution changes without matching names or category counts."""
    p = logits.float().softmax(1)
    def distance(x,dim):
        return .5*x.diff(dim=dim).abs().sum(1)
    # Preserve the teacher's horizontal and vertical layout. No wrap at
    # image boundaries, no comparison across cameras or examples.
    return sum((distance(p,i)-distance(q,i)).square().mean() for i in (2,3))*.5


def loss(logits, targets, mode):
    if mode not in MODES[1:]:
        raise ValueError('Expected a teacher policy')
    raw = targets[0 if mode in ('binary','full','masked') else 1]
    if (logits.ndim!=4 or logits.size(1)!=17 or raw.shape!=(
            len(logits),19,2*logits.size(2),2*logits.size(3))):
        raise ValueError('Misaligned camera grids')
    q = distribution(raw.to(logits.device))
    if mode in ('binary','prob'):
        return binary_loss(logits, q)
    if mode=='edge':
        return edge_loss(logits,q)
    return semantic_loss(logits,q,full=mode=='full')
