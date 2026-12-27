"""Conserve all image depth weights, separate visual content before BEV pooling.

The original all_restore projection and the original group evidence are
the zero-effect control. 'shared' also sends the new joint masses to the
existing time correction. No position-dependent schedule is read.
"""
from typing import NamedTuple
import torch
from tools.eval import cross_v255 as x, distribute_v259 as d

o,t,f,c,tr = x.o,x.t,x.f,x.c,x.tr
require,digest = x.require,x.digest
VIEW = (6,16,44)
MODES = ('same','local','reverse','negate','linear','blind','shuffle','legacy','legacy_flip',
         'shared','shared_reverse','trace_only','centroid')


class Material(NamedTuple):
    p: torch.Tensor
    x: torch.Tensor
    z: torch.Tensor
    a: torch.Tensor
    valid: torch.Tensor
    loc: torch.Tensor
    physical: torch.Tensor
    sites: object
    scale: torch.Tensor
    field: torch.Tensor
    original: torch.Tensor


def obtain(model,prior,image,k,e):
    xyz = t.space.frustum(k,e)
    p,visual = t.space.distributions(model,image)
    z,a = prior(image,xyz)
    native = t.space.locations(xyz)
    sites = c.quick.sites(xyz,p,'top2')
    def total(s):
        w = p.flatten().index_select(0,s.depth)
        return w.new_zeros((s.batches,)).index_add_(0,s.column//40000,w)
    full,thin = total(native),total(sites)
    ratio = torch.where(thin>0,full/thin.clamp_min(1.e-20),torch.ones_like(thin))
    require(sites.batches==1,'No cross-frame prototype sharing')
    physical = o.flatten(x.joint.q.effective(xyz,sites))
    loc,ok = map(o.flatten,f.labels.cell_indices(xyz))
    pf,zf,af = o.flatten(p),o.flatten(z),o.flatten(a)
    trace = tr.reduce(pf,ok,loc,zf,af,'paired',2).half()
    original = t.space.pool(sites,p,visual)*ratio[:,None,None,None]
    return Material(p,visual,zf,af,ok,loc,physical,sites,ratio,trace,original)


def new_trace(plan,material):
    """Reuse the same class-distance measure at the output of the 3D net.

    If the public top2 projection omitted a legal physical address, keep
    the original independent probability there. There is no extra visual
    contribution. This is only a guard for floating-point boundaries.
    """
    i,j = torch.where(material.valid)
    q = plan.joint(i,j).clamp_min(0.)
    p = o.flatten(material.p)[i,j]
    q = torch.where(material.physical[i,j,None],q,p[:,None]*plan.classes[i])
    ids = tr.compact(material.loc[i,j],2)
    v = q.new_zeros((80000,18)).index_add_(0,ids,torch.cat([q,p[:,None]],1))
    state = (v[:,:17]/(1.+v[:,17:18])).sqrt().half()
    return torch.cat([state,material.field[:,17:]],1)


def residual(mat,mode):
    if mode not in MODES:
        raise ValueError('Unknown control')
    p,z,v = o.flatten(mat.p),mat.z,o.flatten(mat.x)
    w = p*mat.physical
    if mode=='same':
        return None,torch.zeros_like(w),torch.zeros_like(v)
    if mode in ('legacy','legacy_flip','centroid'):
        plan = o.assign(p,mat.physical,mat.a,z,'paired')
        if mode=='centroid':
            features = d.divide(plan.classes.T@v,plan.classes.sum(0)[:,None])
            return None,plan.delta,plan.contrast@features
        delta,direction = d.directed(w,plan.classes,v,VIEW,plan.delta,plan.contrast)
        return None,delta,direction if mode=='legacy' else -direction
    style = dict(reverse='near',linear='linear',shared_reverse='near').get(mode,'far')
    cue = dict(blind='appearance',shuffle='shuffle').get(mode,'semantic')
    plan = d.split(w,z.softmax(1),v,VIEW,style,cue)
    return plan,plan.amount,plan.vector if mode!='negate' else -plan.vector


def lift(mat,mode,verify=False):
    plan,extra,visual = residual(mat,mode)
    if mode in ('same','trace_only'):
        added = torch.zeros_like(mat.original)
    else:
        added = t.space.pool(mat.sites,o.images(extra,mat.p.shape),o.images(visual,mat.x.shape))
        added = added*mat.scale[:,None,None,None]
    grid = mat.original+added
    cue = new_trace(plan,mat) if mode in ('shared','shared_reverse','trace_only') else mat.field
    probes = None
    if verify:
        conservation = extra.sum(1).abs().max()
        scale = added.norm()/mat.original.norm().clamp_min(1.e-12)
        offset = added.sum((2,3)).abs().max()/mat.original.abs().sum((2,3)).max().clamp_min(1.e-9)
        require(torch.isfinite(grid).all() and conservation<1.e-5 and offset<1.e-5,
                'Visual redistribution violated the per-ray constraint')
        probes = dict(sum_error=float(conservation),global_error=float(offset),relative=float(scale),
                      changed=float((cue.float()-mat.field.float()).abs().mean()),
                      amplitude=float(visual.abs().mean()),motion=float(extra.abs().mean()))
        if plan is not None:
            i,j = torch.where(mat.physical)
            joint = plan.joint(i,j)
            low = joint.min()
            budget = (joint.sum(1)-plan.weights[i,j]).abs().max()
            unrolled = joint.new_zeros(plan.classes.shape).index_add_(0,i,joint)
            qerr = (unrolled-plan.classes*plan.weights.sum(1,keepdim=True)).abs().max()
            require(low>=-1.e-6 and max(qerr,budget)<1.e-5,'Bad joint distribution')
            probes.update(low=float(low),class_error=float(qerr),depth_error=float(budget))
    return grid,cue,probes


class Front:
    def __init__(self,model,prior,mode):
        self.model,self.prior,self.mode = model,prior,mode

    def __call__(self,image,k,e):
        mat = obtain(self.model,self.prior,image,k,e)
        grid,cue,_ = lift(mat,self.mode)
        return self.model.spatial(grid)[0],cue
