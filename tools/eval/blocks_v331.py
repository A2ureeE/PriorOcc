"""Intervene on disjoint weight sets without touching either original network."""
import torch

BLOCKS = ('camera','space','student','allocation','time')
ARMS = {
    'initial':(), 'camera':('camera',), 'space':('space',),
    'original':('camera','space'), 'student':('student',),
    'allocation':('allocation',), 'time':('time',),
    'added':('student','allocation','time'),
    'no_camera':('space','student','allocation','time'),
    'no_space':('camera','student','allocation','time'),
    'old_student':('camera','space','allocation','time'),
    'update52':BLOCKS,
}


def block(key):
    if key.startswith(('body.encoder.', 'body.depth.')):
        return 'camera'
    if key=='body.projection.channel':
        return 'allocation'
    if key.startswith(('body.projection.net.', 'observation.')):
        return 'student'
    if key.startswith('body.'):
        return 'space'
    if key.startswith('clock.'):
        return 'time'
    raise ValueError('Unknown trainable parameter: '+key)


def inspect(first,second):
    wanted = dict(first.named_parameters())
    changes = {k:dict(tensors=0,weights=0,magnitude=0.,difference=0.,largest=0.) for k in BLOCKS}
    reference = first.state_dict()
    if reference.keys()!=second.keys():
        raise ValueError('Checkpoint keys do not match')
    for k,a in reference.items():
        b = second[k]
        if a.dtype!=b.dtype or a.shape!=b.shape or not b.isfinite().all():
            raise ValueError('Changed tensor specification '+k)
        if k not in wanted:
            if not torch.equal(a,b):
                raise ValueError('Changed fixed buffer '+k)
            continue
        r = changes[block(k)]
        r['tensors'] += 1
        r['weights'] += a.numel()
        err = b.double()-a.double()
        r['magnitude'] += float(a.double().square().sum())
        r['difference'] += float(err.square().sum())
        r['largest'] = max(r['largest'],float(err.abs().max()))
    for r in changes.values():
        if not r['tensors'] or r['largest']<=0.:
            raise ValueError('No update in one group')
        r['relative_l2'] = (r['difference']/max(r['magnitude'],1.e-30))**.5
    return changes


def combine(first,second,arm):
    blocks = ARMS[arm]
    wanted = dict(first.named_parameters())
    return {k:second[k] if k in wanted and block(k) in blocks else v for k,v in first.state_dict().items()}
