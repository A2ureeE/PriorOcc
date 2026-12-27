"""Sparse inverse projection of column surfaces, with one finite budget per RGB cell."""
from typing import NamedTuple
import torch

HEIGHT,WIDTH,BINS = 16,44,88
PIXELS = HEIGHT*WIDTH


class Query(NamedTuple):
    voxel: torch.Tensor   # B,Y,X,Z flattened
    pixel: torch.Tensor   # B,view,image_y,image_x flattened
    depth: torch.Tensor   # Depth index in that view
    valid: torch.Tensor   # Invalid candidates must remain bitwise unchanged


@torch.no_grad()
def camera_matrices(points):
    """Invert exactly the affine frustum convention from the existing input adapter.

    The basis vectors correspond to one feature cell at unit depth. Use the full
    extent of the raster to make finite differences insensitive to FP32 noise.
    """
    if points.ndim!=5 or points.shape[1:]!=(88,16,44,3) or len(points)%6:
        raise ValueError('Expected aligned camera frusta')
    a = points[:,0,0,0].float()
    b = points[:,-1,0,0].float()
    ray = (b-a)/43.5
    origin = a-ray*1.25
    dx = (points[:,-1,0,-1].float()-b)/(44.75*43)
    dy = (points[:,-1,-1,0].float()-b)/(44.75*15)
    inverse,status = torch.linalg.inv_ex(torch.stack((dx,dy,ray),dim=2))
    if not points.is_cuda and status.any():
        raise ValueError('Singular camera matrix')
    proj = torch.cat((inverse,-(inverse@origin.unsqueeze(-1))),dim=-1)
    return proj.view(-1,6,3,4)


@torch.no_grad()
def project(coords,projection):
    """Prefer a view near its optical axis. Choose using calibration only."""
    b,n = coords.shape[:2]
    if (coords.shape!=(b,n,3) or projection.shape!=(b,6,3,4) or
            coords.device!=projection.device or coords.dtype!=torch.float32):
        raise ValueError('Expected B,N,3 points and corresponding camera matrices')
    mat = projection.flatten(1,2)
    rays = torch.baddbmm(mat[:,:,3:],mat[:,:,:3],coords.transpose(1,2))
    x,y,d = rays.view(b,6,3,n).unbind(2)
    u,v = x/d.clamp_min(.01),y/d.clamp_min(.01)
    valid = ((d>=1.)&(d<45.)&(u>=-.5)&(u<43.5)&(v>=-.5)&(v<15.5))
    angle = (u-21.5).square()+(v-7.5).square()
    best,cam = angle.masked_fill(~valid,1.e6).min(1)
    seen = best<1.e6
    def take(t,shift,scale,size):
        q = t.gather(1,cam[:,None])[:,0]
        coord = ((q+shift)*scale).floor().long().clamp(0,size-1)
        return torch.where(seen,coord,0)
    ix,iy,depth = take(u,.5,1.,44),take(v,.5,1.,16),take(d,-1.,2.,88)
    global_cam = cam+6*torch.arange(b,device=coords.device)[:,None]
    return (global_cam*16+iy)*44+ix,depth,seen


@torch.no_grad()
def propose(y,points):
    """One likely support at each of two height ranges for every 0.4 m column."""
    if y.shape[1:]!=(200,200,16,18) or len(points)!=6*len(y):
        raise ValueError('Mismatch between XYZ logits and observation frusta')
    free = y.transpose(1,2)[...,17]
    z = torch.stack((free[...,:4].argmin(-1),4+free[...,4:].argmin(-1)),dim=-1)
    z = z.view(len(y),80000)
    xy = torch.arange(80000,device=y.device)//2
    x,y0 = xy%200,xy//200
    xyz = torch.stack((x.expand_as(z),y0.expand_as(z),z),-1).float()
    xyz = (xyz+.5)*.4-xyz.new_tensor([40.,40.,1.])
    pixel,d,seen = project(xyz,camera_matrices(points))
    pillar = xy+torch.arange(len(y),device=z.device)[:,None]*40000
    return Query(*[item.flatten() for item in (pillar*16+z,pixel,d,seen)])


def reduce(values,pixel,count):
    return values.new_zeros((count,values.size(-1))).index_add_(0,pixel,values)


def allocate(q,depth,anchor,reliability,pixel,count,mode):
    """Split each cell's class budget between its queried surfaces and a reserve.

    The product control preserves both delivered voxel mass and class totals.
    The shared control preserves the same total but gives every class the same
    compatibility with the coarse 3D proposal.
    """
    if (mode not in ('matched','product','shared','repeat') or q.ndim!=2 or
            q.shape[1]!=17 or q.shape!=reliability.shape or anchor.shape!=(count,17)
            or q.shape[0]!=len(pixel) or depth.shape!=pixel.shape):
        raise ValueError('Unmatched semantic budget inputs')
    if mode=='repeat':
        return q*depth[:,None]
    raw = q*depth[:,None]*reliability
    norm = reduce(raw,pixel,count)
    assigned = raw*(anchor/(norm+.25*anchor).clamp_min(1.e-12))[pixel]
    if mode=='shared':
        common = q*depth[:,None]*reliability.mean(1,keepdim=True)
        delivered = reduce(assigned,pixel,count)
        assigned = common*(delivered/reduce(common,pixel,count).clamp_min(1.e-12))[pixel]
    if mode=='product':
        totals = reduce(assigned,pixel,count)
        mean = totals/totals.sum(1,keepdim=True).clamp_min(1.e-12)
        assigned = assigned.sum(1,keepdim=True)*mean[pixel]
    return assigned


def read(qry,dp,pack):
    """Recover the same rank-two conditional even where the original lift had no point."""
    anchor,_,u,v,lifter = pack
    pixel,d = qry.pixel,qry.depth
    index = (pixel//PIXELS*BINS+d)*PIXELS+pixel%PIXELS
    score = anchor.float().permute(0,2,3,1).reshape(-1,17)
    joint = torch.bmm(u.index_select(0,index)[:,None,:],v.index_select(0,pixel)).squeeze(1)
    q = torch.softmax(score.index_select(0,pixel)+lifter.j_scale.float()*joint,dim=1)
    p = dp.flatten().index_select(0,index).float()*qry.valid
    return q,p,score.softmax(1)


class SurfaceReadout(torch.nn.Module):
    """Shared 17-class correction for the two proposed surfaces, no second spatial net."""
    def __init__(self):
        super().__init__()
        # Avoid random draws even at construction. Neutral for old checkpoints.
        self.weight = torch.nn.Parameter(torch.zeros(18,34))

    def forward(self,y,points,dp,pack,mode):
        qry = propose(y,points)
        q,depth,prior = read(qry,dp,pack)
        flat = y.transpose(1,2).reshape(-1,18)
        source = flat.index_select(0,qry.voxel)
        logprob = source[:,:17]
        # Let the coarse decoder nominate sites, but do not reward it for
        # manufacturing agreement. The image and depth paths remain live.
        base = logprob.detach().softmax(1)
        occupied = (-source[:,17:].detach()).sigmoid()
        confidence = (.5+occupied)*(.5+8.5*base)
        evidence = allocate(q,depth,prior,confidence,qry.pixel,len(prior),mode)
        innovation = evidence-evidence.sum(1,keepdim=True)*base
        shift = torch.nn.functional.linear(17*torch.cat((evidence,innovation),dim=1),self.weight)
        new_sem = logprob+shift[:,:17]
        # Equal normalizers cancel exactly under neutral initialization.
        change = new_sem.logsumexp(-1,keepdim=True)-logprob.logsumexp(-1,keepdim=True)
        touched = torch.cat((new_sem-change,source[:,17:]+shift[:,17:]),dim=-1)
        result = flat.index_copy(0,qry.voxel,touched)
        return result.view(len(y),200,200,16,18).transpose(1,2)
