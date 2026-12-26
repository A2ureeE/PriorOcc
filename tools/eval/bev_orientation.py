"""Change only the training coordinate frame of the shared spatial network.

The lift, RGB branch, depth rays, targets, histories and inference are unmodified.
Each original forward uses one grid action. There is no test-time averaging.
"""
import numpy as np

MODES = ('mirror','orbit')


def schedule(mode,n,epochs,seed):
    if mode not in MODES or n<1 or epochs<1 or seed<0:
        raise ValueError('Expected a training view schedule')
    # For any complete block, each frame uses each transform exactly once.
    size = 2 if mode=='mirror' else 8
    rng = np.random.default_rng([seed,123])
    keys = rng.random(((epochs+size-1)//size,n,size))
    return keys.argsort(-1).transpose(0,2,1).reshape(-1,n)[:epochs]


def action(grid,code,*,axes=(-2,-1),inverse=False):
    """Axes in (lateral Y, longitudinal X) order, regardless of storage."""
    y,x = axes
    if not (0<=code<8 and grid.size(y)==grid.size(x)):
        raise ValueError('Expected a square BEV grid and a D4 action')
    flip = ([y] if code&1 else [])+([x] if code&2 else [])
    if code&4 and not inverse:
        grid = grid.transpose(y,x)
    if flip:
        grid = grid.flip(flip)
    if code&4 and inverse:
        grid = grid.transpose(y,x)
    return grid


def in_frame(net,visual,compact,code):
    """The shared net, its geometry channels and its semantic channels rotate together."""
    if not net.training:
        raise ValueError('Grid augmentation is training-only')
    logits,aux = net(action(visual,code),action(compact,code),hist_compact=None,return_aux=True)
    # Training consumes just the auxiliary BEV classifier plus the full XYZ logits.
    for key in ('p_vg_log','pv_h','w_pil_h'):
        if aux.get(key) is not None:
            aux[key] = action(aux[key],code,inverse=True)
    return action(logits,code,axes=(2,1),inverse=True),aux
