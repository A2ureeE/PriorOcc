"""Conditional nonempty odds from class-specific 2D evidence and depth.

No parameters depend on camera, scene, spatial bin, or future horizon.
The residual has a general class-bias part and a small shared part tied
to the identity of the predicted 2D class.
"""
from typing import NamedTuple
import numpy as np
from scipy.optimize import minimize
import torch
from tools.eval import residual_v283 as geom

TASKS = ('bias','depth','flat','joint','shift','cross','cross_joint','cross_shift')
TESTS = ('frozen',*TASKS,'wrong','reverse','cross_wrong','cross_reverse')
C = 17
D = geom.WIDTH


class Inputs(NamedTuple):
    depth: torch.Tensor  # average ray geometry [N,D]
    same: torch.Tensor   # class-matched products [N,C,D]

    def subset(self,k):
        return Inputs(self.depth[k],self.same[k])


class Weights(NamedTuple):
    geometric: torch.Tensor  # D x C, constant column includes class biases
    mixing: torch.Tensor     # C x C, unconstrained competing evidence
    gain: torch.Tensor       # D, shared over classes


def state(phi,q,hits,where,n):
    pairs = geom.design(phi,q.sqrt(),hits,where,n)
    visits = torch.bincount(where,minlength=n)
    if len(visits)!=n or (visits==0).any():
        raise ValueError('Incomplete voxel coverage')
    f = q.new_zeros((n,D))
    f.index_add_(0,where,phi.reshape(-1,D).index_select(0,hits))
    return Inputs(f/visits[:,None],pairs)


def reverse(data):
    rev = torch.ones_like(data.depth[0])
    rev[3] = -1.
    return Inputs(data.depth*rev,data.same*rev)


def scores(data,w):
    return (data.depth@w.geometric+data.same[:,:,0]@w.mixing+
            (data.same.reshape(-1,D)@w.gain).reshape(-1,C))


def layout(data,arm):
    if arm not in TASKS:
        raise ValueError('Unknown intervention')
    x = data.depth[:,:1] if arm=='bias' else data.depth
    if arm.startswith('cross'):
        x = torch.cat([x,data.same[:,:,0]],1)
    size = 0 if arm in ('bias','depth','cross') else 1 if arm=='flat' else D
    return x.contiguous(),data.same.reshape(-1,D)[:,:size].contiguous()


def expand(coefs,gain):
    geometry = coefs.new_zeros((D,C))
    mixing = coefs.new_zeros((C,C))
    shared = coefs.new_zeros(D)
    geometry[:min(len(coefs),D)] = coefs[:D]
    if len(coefs)>D:
        mixing[:] = coefs[D:]
    shared[:len(gain)] = gain
    return Weights(geometry,mixing,shared)


def balancing(y,balanced):
    n = torch.bincount(y,minlength=C)
    if len(n)!=C:
        raise ValueError('Only observed nonempty labels are allowed in fitting')
    a = torch.rsqrt(n.clamp_min(1).float()) if balanced else torch.ones_like(n,dtype=torch.float32)
    values = a.index_select(0,y)
    return values/values.mean()


def basis(x):
    """Reparameterize, keeping the spherical unit penalty on original coefficients."""
    eye = torch.eye(x.shape[1],dtype=torch.float64)
    gram = (x.T@x).double()
    eig,rot = torch.linalg.eigh(gram)
    return rot*torch.rsqrt(1.+eig.clamp_min(0.)/C)[None,:]


def fit(data,z,y,arm,balanced,maxiter=96):
    if z.shape!=(len(y),C) or y.ndim!=1 or len(y)!=len(data.depth) or len(y)==0:
        raise ValueError('Incompatible conditional labels')
    x,u = layout(data,arm)
    freq = balancing(y,balanced)
    index = torch.arange(len(y))
    p,q = x.shape[1],u.shape[1]
    a = basis(x*freq.sqrt()[:,None])
    b = basis((u.reshape(len(y),C,q)*freq.sqrt()[:,None,None]).reshape(len(y)*C,q)) if q else None
    def unpack(vec):
        theta = torch.from_numpy(vec)
        matrix = a@theta[:p*C].view(p,C)
        gain = b@theta[p*C:] if q else theta[p*C:]
        return matrix,gain

    def objective(vec):
        mat,gain = unpack(vec)
        logits = torch.addmm(z,x,mat.float())
        if q:
            logits.add_((u@gain.float()).view(-1,C))
        logp = logits.log_softmax(1)
        loss = -(logp[index,y]*freq).sum(dtype=torch.float64)
        loss += .5*(mat.square().sum()+gain.square().sum())
        grad = logp.exp()
        grad[index,y] -= 1.
        grad.mul_(freq[:,None])
        dm = (a.T@((x.T@grad).double()+mat)).flatten()
        if q:
            ds = b.T@((u.T@grad.flatten()).double()+gain)
            dm = torch.cat([dm,ds])
        return float(loss),dm.numpy()

    initial = np.zeros(p*C+q)
    start = objective(initial)[0]
    sol = minimize(objective,initial,method='L-BFGS-B',jac=True,
                   options=dict(maxiter=maxiter,ftol=1.e-9,gtol=2.e-4,maxls=32))
    mat,gain = (w.float() for w in unpack(sol.x))
    fitted = expand(mat,gain)
    if not np.isfinite(sol.fun) or sol.fun>start+1.e-6 or not np.isfinite(sol.jac).all():
        raise ValueError('Fit did not descend')
    return fitted,dict(initial=start/len(y),final=float(sol.fun)/len(y),
                       steps=int(sol.nit),success=bool(sol.success),reason=str(sol.message),
                       grad=float(np.abs(sol.jac).max()),weights=[w.tolist() for w in fitted])


def infer(data,shifted,fitted):
    variant = reverse(data)
    yield 'frozen',torch.zeros_like(data.same[:,:,0])
    for k in TASKS:
        yield k,scores(shifted if k.endswith('shift') else data,fitted[k])
    for prefix in ('','cross_'):
        w = fitted[prefix+'joint']
        yield prefix+'wrong',scores(shifted,w)
        yield prefix+'reverse',scores(variant,w)
