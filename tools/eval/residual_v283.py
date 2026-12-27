"""Image-dependent correction of empty vs occupied log odds along a ray.

A 17 by 6 weight matrix is applied once per image feature. The depth
field then needs only weighted sums of six scalars per depth. The same
projection is used for training and dense label-free inference.
"""
import math
import torch
import numpy as np
from scipy.optimize import minimize

WIDTH = 6
LABELS = 17
TASKS = ('bias','depth','class','add','joint','shift','direct')
TESTS = ('unchanged',*TASKS,'naive','wrong','reverse')


def features(p):
    """Only measured probabilities, no sensor identity or XY input."""
    if p.ndim!=2 or p.shape[1]!=88:
        raise ValueError('88 physical distance bins')
    before = p.cumsum(-1)-p*.5
    order = (2.*before-1.).clamp(-1.,1.)
    padded = torch.nn.functional.pad(p,(1,1))
    neighborhood = padded[:,2:]+p+padded[:,:-2]
    entropy = -(p*p.clamp_min(1.e-30).log()).sum(-1,keepdim=True)/math.log(88.)
    return torch.stack([torch.ones_like(p),torch.log1p(p*88.)/math.log(89.),
                        neighborhood.clamp_min(0.).sqrt(),order,1.-order.square(),entropy.expand_as(p)],2)


def wrong(q):
    if q.shape!=(4224,LABELS):
        raise ValueError('Expected six disjoint 16 by 44 maps')
    return q.view(6,16,44,LABELS).roll(22,2).reshape_as(q)


def design(phi,q,hits,where,n):
    """Sufficient statistic averaged over all camera-depth hits on a voxel."""
    if q.shape!=(len(phi),LABELS) or phi.shape[1:]!=(88,WIDTH) or hits.shape!=where.shape:
        raise ValueError('Unregistered geometry and observations')
    x = q.index_select(0,hits//88)
    d = phi.view(-1,WIDTH).index_select(0,hits)
    state = q.new_zeros((n,LABELS,WIDTH))
    state.index_add_(0,where,x[:,:,None]*d[:,None,:])
    visits = torch.bincount(where,minlength=n).to(q.dtype)
    return state/visits.clamp_min(1.)[:,None,None]


def variables(state,arm):
    if arm=='bias':
        return torch.ones_like(state[:,:1,0])
    if arm=='depth':
        return state.sum(1)
    if arm=='class':
        return state[:,:,0]
    if arm=='add':
        return torch.cat([state.sum(1),state[:,:,0]],1)
    if arm not in TASKS:
        raise ValueError('Unknown model')
    return state.flatten(1)


def embed(theta,arm):
    matrix = theta.new_zeros((LABELS,WIDTH))
    if arm=='bias':
        matrix[:,0] = theta
    elif arm=='depth':
        matrix[:] = theta
    elif arm=='class':
        matrix[:,0] = theta
    elif arm=='add':
        matrix[:] = theta[:WIDTH]
        matrix[:,0] += theta[WIDTH:]
    elif arm in TASKS:
        matrix[:] = theta.reshape_as(matrix)
    else:
        raise ValueError('No such model')
    return matrix


def fit(state,offset,target,arm):
    """Convex logistic regression. All methods use equal priors per coefficient."""
    matrix = variables(state,arm).contiguous()
    if target.shape!=offset.shape or target.shape!=(len(state),):
        raise ValueError('One offset and target per training voxel')
    if arm=='direct':
        offset = torch.zeros_like(offset)
    def objective(v):
        w = torch.from_numpy(v).to(matrix.dtype)
        score = torch.addmv(offset,matrix,w)
        # Stable summed likelihood and one unit Gaussian prior per coefficient.
        piece = torch.nn.functional.softplus((1.-target*2.)*score)
        loss = piece.sum(dtype=torch.float64)+.5*w.double().square().sum()
        grad = torch.mv(matrix.T,torch.sigmoid(score)-target)+w
        return float(loss),grad.double().numpy()
    initial = np.zeros(matrix.shape[1])
    r = minimize(objective,initial,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=160,ftol=1.e-9,gtol=1.e-4,maxls=40))
    coef = torch.as_tensor(r.x,dtype=state.dtype)
    full = embed(coef,arm)
    torch.testing.assert_close((state[:256]*full).sum((1,2)),matrix[:256]@coef,atol=2.e-5,rtol=1.e-5)
    if not np.isfinite(r.fun) or not np.isfinite(r.x).all():
        raise ValueError('Nonfinite fit')
    return full,dict(n=len(state),steps=int(r.nit),stop=str(r.message),success=bool(r.success),
                     final=float(r.fun)/len(state),parameters=len(coef),
                     grad_per_voxel=float(np.abs(r.jac).max()/len(state)),weights=full.tolist())


def infer(phi,q,hits,where,n,models):
    """Return scores before addition of the frozen 3D offset."""
    coefs = torch.stack([models.get(k,models['joint']) for k in TESTS])
    values = (q@coefs.transpose(0,1).flatten(1)).view(len(q),len(TESTS),WIDTH)
    displaced = wrong(q)
    for key in ('shift','wrong'):
        i = TESTS.index(key)
        values[:,i] = displaced@coefs[i]
    values[:,TESTS.index('reverse'),3].neg_()
    values[:,TESTS.index('naive')] = values[:,TESTS.index('direct')]
    values[:,0].zero_()
    score = (values.index_select(0,hits//88)*phi.view(-1,WIDTH).index_select(0,hits)[:,None]).sum(-1)
    pooled = q.new_zeros((n,len(TESTS))).index_add_(0,where,score)
    use = torch.bincount(where,minlength=n)
    return pooled/use.clamp_min(1.)[:,None]


def projected(p,q,weight,location,valid,size=640000):
    """Deployment. No supervision, voxel scores or labels are accepted."""
    if (q.shape!=(len(p),LABELS) or weight.shape!=(LABELS,WIDTH)
            or location.shape!=p.shape or valid.shape!=p.shape or valid.dtype!=torch.bool):
        raise ValueError('Unmatched ray support')
    v = (features(p)*(q@weight)[:,None]).sum(-1)
    safe = location.masked_fill(~valid,0).flatten()
    vote = p.new_zeros(size).index_add_(0,safe,(v*valid).flatten())
    count = p.new_zeros(size).index_add_(0,safe,valid.flatten().to(v.dtype))
    return vote/count.clamp_min(1.)
