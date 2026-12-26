"""Training-only proxy coordinates for front surface and ray-support losses.

The evaluation grid, labels, camera poses, image features, raw laser depth,
and network outputs are unchanged. This corrects a projection target only.
"""
import torch

MODES = ('plain','surface','mass','both','global')
SURFACE = ('surface','both','global')
MASS = ('mass','both','global')


@torch.no_grad()
def proxy(labels, visible, *, rigid=False, levels=2):
    """Move flat classes 11..14 up in the ray target, carrying visibility.

    Vacated entries become unlabelled free space for ray tracing. A fixed
    occupant (including an invisible or unknown one) always wins a collision.
    The rigid control shifts all known non-free classes. No z wrapping.
    """
    if (labels.shape!=visible.shape or labels.ndim not in (3,4) or
            visible.dtype!=torch.bool or labels.is_floating_point() or
            not isinstance(levels,int) or not 0<levels<labels.size(-1)):
        raise ValueError('Expected paired XYZ class ids and camera visibility masks')
    move = ((labels>=0)&(labels<17)) if rigid else ((labels>=11)&(labels<=14))
    target = labels.masked_fill(move,17)
    mask = visible & ~move
    paste = move[...,:-levels] & (target[...,levels:]==17)
    target[...,levels:] = torch.where(paste,labels[...,:-levels],target[...,levels:])
    mask[...,levels:] = torch.where(paste,visible[...,:-levels],mask[...,levels:])
    return target,mask


def targets(mode,labels,visible,*,kind):
    if mode not in MODES or kind not in ('surface','mass'):
        raise ValueError('Unknown training proxy')
    if mode in (SURFACE if kind=='surface' else MASS):
        return proxy(labels,visible,rigid=mode=='global')
    return labels,visible


def supervision(mode,points,labels,visible,grid,original,original_pairs):
    """Return classification, pair targets and the three joint-loss inputs."""
    from tools.eval.priorocc_surface_pairs import surface_targets
    if mode not in MODES:
        raise ValueError('Unknown training proxy')
    if mode=='plain':
        return original,original_pairs,original,labels,visible
    y,m = proxy(labels,visible,rigid=mode=='global')
    shifted,pairs = surface_targets(points,y,m,grid)
    front = (shifted,pairs) if mode in SURFACE else (original,original_pairs)
    joint = (shifted,y,m) if mode in MASS else (original,labels,visible)
    return front+joint
