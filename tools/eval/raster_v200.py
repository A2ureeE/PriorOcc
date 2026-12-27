"""A fixed budget of 16 feature rows, with one physical footprint per row.

Rows are intervals in *original image edge* coordinates. A focal-length or
attitude change moves the intervals, so resampling the JPEG, assigning
LiDAR returns, lifting centres and projecting labels use one shared grid.
"""
import numpy as np
from PIL import Image
import torch
from tools.eval import camera_v196 as base, priorocc_surface_pairs as surface

ensure = base.ensure
SPECS = ('full','bottom','principal','horizon','below','bands')


def cuts(k,s2e,spec):
    """k uses the full-raster 704 x 256 pixel centres. Return 17 raw Y edges."""
    ensure(spec in SPECS and k.shape[-2:]==(3,3) and s2e.shape==k.shape[:-2]+(4,4)
           and np.isfinite(k).all() and np.isfinite(s2e).all(),'Unexpected calibration')
    raw = k.astype(np.float64)
    fy = raw[...,1,1]*900/256
    principal = (raw[...,1,2]+.5)*900/256
    r = s2e.astype(np.float64)
    ensure((fy>0).all() and (np.abs(r[...,2,1])>.6).all(),'Expected outward-facing cameras')
    # Gravity is approximated by the vertical of the chosen ego frame.
    horizon = principal-fy*r[...,2,2]/r[...,2,1]
    p = np.arange(17,dtype=np.float64)/16
    if spec in ('full','bottom'):
        lower = 140/.44 if spec=='bottom' else 0.
        edge = np.broadcast_to(lower+(900.-lower)*p,fy.shape+(17,)).copy()
    elif spec=='bands':
        a = np.clip(horizon-.09*fy,180.,430.)[...,None]
        b = np.clip(horizon+.21*fy,650.,830.)[...,None]
        edge = np.concatenate((np.arange(2)*a/2,a+(b-a)*np.arange(12)/12,
                               b+(900.-b)*np.arange(3)/2),axis=-1)
    else:
        center = dict(principal=principal,horizon=horizon,below=horizon+.06*fy)[spec]
        c = np.clip(center/900.,.35,.75)[...,None]
        # One 40 cm ground-truth voxel at 16 m in the densest band.
        a = np.clip(.025*fy*16/900.,.42,.70)[...,None]
        d = p-c
        edge = 900.*(c+d*(a+(1-a)*(d/np.where(d<0,c,1-c))**2))
    if spec!='bottom':
        edge[...,0] = 0.
    edge[...,-1] = 900.
    ensure((np.diff(edge,axis=-1)>0).all() and (edge>=0).all() and (edge<=900).all(),
           'Non-monotone sampling plan')
    return edge.astype(np.float32)


def render(rgb,edge,*,cubic=False):
    """Antialias each row across the complete source, never across a cropped tile."""
    ensure(rgb.mode=='RGB' and rgb.size==(1600,900) and edge.shape==(17,)
           and (np.diff(edge)>0).all() and edge[0]>=0. and edge[-1]<=900.,'Bad RGB raster')
    kernel = Image.BICUBIC if cubic else Image.BILINEAR
    width = rgb.resize((704,900),kernel)
    grid = Image.new('RGB',(704,256))
    for j,(lo,hi) in enumerate(zip(edge,edge[1:])):
        row = width.resize((704,16),kernel,box=(0.,float(lo),704.,float(hi)))
        grid.paste(row,(0,j*16))
    return np.asarray(grid,dtype=np.uint8)


def bins(u,v,edge):
    """Input u, v are sensor pixel coordinates plus half a pixel. Right limit excluded."""
    ix = np.floor(u*(704/1600)/16).astype(np.int32)
    iy = np.searchsorted(edge,v,side='right')-1
    return ix,iy,(ix>=0)&(ix<44)&(iy>=0)&(iy<16)


def returns(points,pose,extrinsics,raw,edges):
    """LiDAR is used only for the training split."""
    ensure(points.ndim==2 and points.shape[1]==3 and pose.shape==(4,4)
           and extrinsics.shape==(6,4,4) and raw.shape==(6,3,3)
           and edges.shape==(6,17),'Incorrect calibration for range supervision')
    transform = base.ar.adapter._transform
    homo = np.concatenate((points,np.ones((len(points),1),np.float32)),1)
    ego = transform(pose,homo.T)
    ranges = np.full((6,16,44),np.inf,np.float32)
    for dst,m,k,edge in zip(ranges,extrinsics,raw,edges):
        xyz = transform(np.linalg.inv(m),ego).T[:,:3]
        x,y,z = xyz[(xyz[:,2]>=1.)&(xyz[:,2]<45.)].T
        ix,iy,ok = bins(k[0,0]*x/z+k[0,2]+.5,k[1,1]*y/z+k[1,2]+.5,edge)
        np.minimum.at(dst,(iy[ok],ix[ok]),z[ok])
    ranges[~np.isfinite(ranges)] = 0.
    return ranges


@torch.no_grad()
def rays(k,s2e,edges,device):
    """Centre XYZ, and the two physical offsets to a quadrant, including depth."""
    n = len(k)
    ensure(k.shape==(n,3,3) and s2e.shape==(n,4,4) and edges.shape==(n,17),
           'Require one edge vector per camera')
    with torch.autocast(device_type=torch.device(device).type,enabled=False):
        K = k.to(device=device,dtype=torch.float32)
        poses = s2e.to(device=device,dtype=torch.float32)
        edges = edges.to(device=device,dtype=torch.float32)*(256/900)
        widths = edges.diff(dim=1)
        centres = .5*(edges[:,1:]+edges[:,:-1])- .5
        D = torch.arange(88,device=device,dtype=torch.float32)*.5+1.25
        U = torch.arange(44,device=device,dtype=torch.float32)*16.+7.5
        f = poses[:,:3,:3]@torch.linalg.inv(K)
        # Scale the small ray table first. Keep the depth dimension implicit
        # until we need world points. Both offsets broadcast along columns.
        plane = (f[:,None,None,:,0]*U[None,None,:,None]+
                 f[:,None,None,:,1]*centres[:,:,None,None]+f[:,None,None,:,2])
        depth = D[None,:,None,None,None]
        points = depth*plane[:,None]+poses[:,None,None,None,:3,3]
        dx = depth*(4.*f[:,None,None,None,:,0])
        dy = depth*(.25*widths[:,None,:,None,None]*f[:,None,None,None,:,1])
        return points,dx,dy


@torch.no_grad()
def targets(geometry,gt,visible,grid):
    points,dx,dy = geometry
    n,_,h,w,_ = points.shape
    ensure(dx.shape==(n,88,1,1,3) and dy.shape==(n,88,h,1,3)
           and (h,w)==(16,44),'Rows must use independent footprints')
    pairs = [surface.first_hit(points+d,gt,visible,grid)
             for d in (-dx-dy,-dx+dy,dx-dy,dx+dy)]
    depth,cls = (torch.stack(r) for r in zip(*pairs))
    q = points.new_zeros((17,n*h*w))
    q.scatter_add_(0,cls.clamp_min(0),(cls>=0).float())
    q = (q/q.sum(0,keepdim=True).clamp_min(1.)).view(17,n,h,w).transpose(0,1).contiguous()
    return q,surface.hit_pairs(depth,cls),(depth,cls)
