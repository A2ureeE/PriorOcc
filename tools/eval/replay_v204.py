"""Backpropagate the complete six-camera loss with three image replays per scene.

The encoder must act independently on cameras with fixed running statistics.
Only its vector-Jacobian product is sampled. All downstream gradients are
computed from all views and real temporal windows before any sampling.
"""
from contextlib import nullcontext
from hashlib import sha256
import torch
from torch.autograd.function import once_differentiable

MODES = ('uniform','magnitude','paired','misaligned')
LIMIT = .125


def matchings(indices):
    if not indices:
        yield ()
        return
    for j in range(1,len(indices)):
        for tail in matchings(indices[1:j]+indices[j+1:]):
            yield ((indices[0],indices[j]),)+tail


GROUPS = tuple(matchings(tuple(range(6))))


def ticket(token,seed,visit):
    """A random permutation and three draws independent of temporal sampling."""
    if not token or min(seed,visit)<0:
        raise ValueError('Need a stable anchor identity and visit')
    key = f'camera-vjp-204/{token}/{seed}/{visit}'.encode()
    words = sha256(key).digest()
    rank = sorted(range(6),key=lambda i:words[i*3:i*3+3])
    # Exactly representable midpoints of 2**22 equal intervals in fp32.
    coins = [(int.from_bytes(words[i:i+3],'big')//4+.5)/(2**22) for i in (18,21,24)]
    return rank,coins


def tickets(tokens,seed,visits,device):
    if not tokens or len(set(tokens))!=len(tokens):
        raise ValueError('Distinct windows required')
    perms,coins = zip(*(ticket(t,seed,visits.get(t,0)) for t in tokens))
    return (torch.tensor(perms,device=device,dtype=torch.long),
            torch.tensor(coins,device=device,dtype=torch.float32),
            torch.tensor(GROUPS,device=device,dtype=torch.long))


def gram(t):
    if t.ndim<2 or len(t)%6:
        raise ValueError('Expected scene-major views')
    x = t.float().reshape(len(t)//6,6,-1)
    return x@x.transpose(1,2)


def proxy(feature,grad):
    """Exact derivative for a hypothetical identity 1x1 mixing of the FPN channels."""
    if feature.shape!=grad.shape or feature.ndim!=4 or len(feature)%6:
        raise ValueError('Expected matched camera features and feature derivatives')
    x,g = feature.float().flatten(2),grad.float().flatten(2)
    return gram(g@x.transpose(1,2))


def pair_risk(matrix,pairs,prob):
    """Trace of the conditional error covariance for independent within-pair draws."""
    b = len(matrix)
    if (matrix.shape!=(b,6,6) or pairs.ndim!=4 or pairs.shape[-2:]!=(3,2)
            or len(pairs)!=b or pairs.shape[:-1]!=prob.shape):
        raise ValueError('Expected B x matchings x 3 disjoint camera pairs')
    scene = torch.arange(b,device=matrix.device)[:,None,None]
    i,j = pairs.unbind(-1)
    return (matrix[scene,i,i]*((1.-prob)/prob)
            +matrix[scene,j,j]*(prob/(1.-prob))-2.*matrix[scene,i,j]).sum(-1)


def policy(matrix,permutation,groups,mode):
    """Return the selected three pairs, and inclusion probability of their first members."""
    b = len(matrix)
    if (matrix.shape!=(b,6,6) or permutation.shape!=(b,6) or groups.shape!=(15,3,2)
            or mode not in MODES):
        raise ValueError('Unexpected risk estimate or camera grouping')
    if mode=='uniform':
        return permutation.view(b,3,2),matrix.new_full((b,3),.5)
    if mode=='misaligned':
        matrix = matrix.roll((1,1),(1,2))
    # Equal-probability random grouping and magnitude grouping use the
    # first perfect matching, after the per-anchor camera permutation.
    combos = groups[:1] if mode=='magnitude' else groups
    pairs = permutation[:,combos]
    norms = matrix.diagonal(dim1=1,dim2=2).clamp_min(0.).sqrt()
    scene = torch.arange(b,device=matrix.device)
    a,d = norms[scene[:,None,None,None],pairs].unbind(-1)
    prob = torch.where(a+d>0,a/(a+d).clamp_min(1.e-30),.5).clamp(LIMIT,1.-LIMIT)
    cost = pair_risk(matrix,pairs,prob)
    choice = cost.argmin(-1)
    return pairs[scene,choice],prob[scene,choice]


def choose(pairs,prob,coins):
    if (pairs.ndim!=3 or pairs.shape[1:]!=(3,2) or prob.shape!=pairs.shape[:2]
            or coins.shape!=prob.shape):
        raise ValueError('Three independent decisions per window required')
    i,j = pairs.unbind(-1)
    left = coins<prob
    cam = torch.where(left,i,j)
    scale = torch.where(left,prob,1.-prob).reciprocal()
    scene = torch.arange(len(prob),device=cam.device)[:,None]
    return (cam+scene*6).flatten(),scale.flatten()


def precision(x):
    return torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False) if x.is_cuda else nullcontext()


class Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx,encoder,mode,draw,images,*parameters):
        if (mode not in MODES or encoder.training or images.requires_grad
                or len(images)%6 or len(draw[0])*6!=len(images) or not parameters):
            raise ValueError('Training expects fixed-statistics independent RGB views')
        ctx.encoder,ctx.mode = encoder,mode
        with precision(images):
            feature = encoder.encode(images,return_scales=False)
        ctx.save_for_backward(images,feature,*draw,*parameters)
        return feature

    @staticmethod
    @once_differentiable
    def backward(ctx,grad):
        images,feature,perm,coins,groups,*params = ctx.saved_tensors
        if ctx.encoder.training:
            raise ValueError('Encoder switched to training statistics during replay')
        with torch.autocast(device_type=grad.device.type,enabled=False):
            if ctx.mode=='uniform':
                matrix = grad.new_zeros((len(perm),6,6),dtype=torch.float32)
            else:
                matrix = proxy(feature,grad)
            pairs,prob = policy(matrix,perm,groups,ctx.mode)
            indices,scale = choose(pairs,prob,coins)
            selected = images.index_select(0,indices)
            outgoing = grad.index_select(0,indices).float()*scale[:,None,None,None]
        with torch.enable_grad():
            with precision(selected):
                out = ctx.encoder.encode(selected,return_scales=False)
            # The network has BF16 outputs on CUDA. Multiplication above happens
            # in fp32 and the VJP casts once to the replay output precision.
            gains = torch.autograd.grad(out,params,grad_outputs=outgoing.to(out.dtype))
        return (None,None,None,None,*gains)


def replay(encoder,mode,draw,images):
    parameters = tuple(p for p in encoder.parameters() if p.requires_grad)
    return Replay.apply(encoder,mode,draw,images,*parameters)
