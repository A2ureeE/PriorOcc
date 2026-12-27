"""Move depth mass within each role using a single earlier spatial posterior.

An unavailable historical sample is neutral. It is not treated as a free
observation and cannot donate its part of a ray's mass. This implementation
contains no target, scene ID, future image, or learned motion label.
"""
from typing import NamedTuple
import torch
from tools.eval import dual_v233 as d, prior_v221 as f, ownership_v221 as o


class Evidence(NamedTuple):
    covered: torch.Tensor
    occupied: torch.Tensor
    mobile: torch.Tensor
    background: torch.Tensor
    vehicle_match: torch.Tensor
    background_match: torch.Tensor
    static_ground: torch.Tensor


MODES = ('occupied','independent','conditional','semantic','static','moving','ground',
         'binary','contrast','untyped','untyped_semantic')


def address(xyz,previous_to_current):
    """Return previous XYZC indices, never a map from a future pose."""
    if xyz.shape[-1]!=3:
        raise ValueError('Missing XYZ')
    if previous_to_current is not None:
        pose = torch.as_tensor(previous_to_current,device=xyz.device,dtype=xyz.dtype)
        if pose.shape!=(4,4):
            raise ValueError('Only one measured increment allowed')
        # Inverse rigid motion. Valid for the observed SE(3) transforms.
        xyz = (xyz-pose[:3,3])@pose[:3,:3]
    return f.labels.cell_indices(xyz)


def evidence(xyz,pose,history,z):
    if (history.shape!=(200,200,16,18) or xyz.shape!=(6,88,16,44,3)
            or z.shape!=(4224,17) or z.device!=history.device):
        raise ValueError('Expected the stored posterior and current calibrated rays')
    loc,keep = address(xyz,pose)
    good = o.flatten(keep)
    idx = o.flatten(loc)
    r = history.reshape(-1,18).index_select(0,idx.reshape(-1)).view(4224,88,18).float()
    r = r/r.sum(-1,keepdim=True).clamp_min(1.e-12)
    classes = torch.arange(17,device=z.device)
    mobile = ((classes>=2)&(classes<=7))|(classes==9)|(classes==10)
    foreground = z.masked_fill(~mobile,-torch.inf).softmax(-1)
    other = z.masked_fill(mobile,-torch.inf).softmax(-1)
    m = (r[:,:,:17]*mobile).sum(2).clamp(0,1)
    b = (r[:,:,:17]*(~mobile)).sum(2).clamp(0,1)
    mm = (r[:,:,:17]*foreground[:,None]).sum(2).clamp(0,1)
    bb = (r[:,:,:17]*other[:,None]).sum(2).clamp(0,1)
    ground = r[:,:,11:15].sum(-1).clamp(0,1)
    return Evidence(good,(m+b).clamp(0,1),m,b,mm,bb,ground)


def movement(plan,e,mode):
    if mode not in MODES:
        raise ValueError('Unknown historical signal')
    weights = plan.mass*e.covered
    parts = d.split(weights,plan.mobile*e.covered)
    m,b = parts
    joint = plan.share*e.vehicle_match+(1.-plan.share)*e.background_match
    if mode in ('untyped','untyped_semantic'):
        h = e.occupied if mode=='untyped' else joint
        return weights*d.center(weights,h)
    if mode=='occupied':
        return d.metric(parts,e.occupied)
    if mode=='independent':
        return d.metric(parts,joint)
    if mode=='conditional':
        share = m/weights.clamp_min(1.e-20)
        return d.metric(parts,share*e.vehicle_match+(1.-share)*e.background_match)
    if mode=='static':
        return b*d.center(b,e.background_match)
    if mode=='ground':
        return b*d.center(b,e.static_ground)
    if mode=='moving':
        return m*d.center(m,e.vehicle_match)
    if mode=='binary':
        return m*d.center(m,e.mobile)+b*d.center(b,e.background)
    if mode=='contrast':
        # Is the agreement with a particular class informative beyond
        # occupied mass? Keep both priorities bounded and scaled equally.
        a = .5+.5*(e.vehicle_match-e.occupied)
        c = .5+.5*(e.background_match-e.occupied)
        return m*d.center(m,a)+b*d.center(b,c)
    return m*d.center(m,e.vehicle_match)+b*d.center(b,e.background_match)
