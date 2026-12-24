"""Training-only least squares on the difference between two existing logits."""
import torch


def fit_change(features, target, penalty=1.e-4):
    """Predict the desired change in sidewalk-minus-road margin from the last hidden layer.

    Include the bias in the penalty. Feature arithmetic is in fp64 to cope with
    nearly collinear channels. No covariance matrix is used during inference.
    """
    if (features.ndim != 2 or target.ndim not in (1, 2) or not len(target)
            or len(features) != len(target) or penalty <= 0):
        raise ValueError('Expected non-empty aligned features, targets and a positive ridge')
    x = torch.nn.functional.pad(features.detach().double(), (0, 1), value=1.)
    system = x.T @ x
    system.diagonal().add_(penalty*len(target))
    return torch.linalg.solve(system, x.T @ target.detach().double()).to(features)


@torch.no_grad()
def update_layer(layer, level, change):
    """Fold into an isolated copy of the existing linear classifier, preserving the pair sum."""
    if (layer.out_features % 18 or not 0 <= level < layer.out_features//18
            or layer.bias is None or change.shape != (layer.in_features+1,)):
        raise ValueError('Expected a biased classifier with 18 classes per height')
    if not torch.isfinite(change).all():
        raise ValueError('Non-finite update')
    for cls, sign in ((11, -.5), (13, .5)):
        i = level*18+cls
        layer.weight[i].add_(change[:-1], alpha=sign)
        layer.bias[i].add_(change[-1], alpha=sign)


@torch.no_grad()
def targets(logits, gt, change):
    """Ablations for the same training sites. Never select voxels at test time."""
    if logits.shape != (len(gt), 18) or change.shape != gt.shape or gt.ndim != 1:
        raise ValueError('Expected one teacher margin and 18 student logits per label')
    gap = logits[:, 13]-logits[:, 11]
    old = logits.argmax(1)
    eligible = (old == 11) | (old == 13)
    # The teacher keeps the current class at exact ties.
    new = torch.where(gap+change == 0, old == 13, gap+change > 0)
    flip = new.float()-(old == 13).float()
    valid = ((gt == 11) | (gt == 13)) & eligible
    correct = valid & (new == (gt == 13))
    # Ground-truth residual control without a teacher correction.
    residual = ((gt == 13).float()-gap.sigmoid())*valid
    return dict(margin=change*eligible, flip=8*flip*eligible,
                repair=8*flip*correct, truth=8*residual,
                soft=8*((gap+change).sigmoid()-gap.sigmoid())*eligible)
