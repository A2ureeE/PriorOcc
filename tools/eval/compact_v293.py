"""Sparse CPU preparation for exactly the two v28.5 world sources.

The original NumPy and SciPy implementation remains the independent
reference. This path uses the same correspondence and velocity equations.
"""
from ctypes import CDLL,c_int
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple
import subprocess
import numpy as np
from tools.eval import history_v285 as hist

link,fc = hist.link,hist.fc
pair = link.pair
N = 40000
SOURCE = Path(__file__).with_name('regions_v293.cpp')
FLAGS = ['-O3','-std=c++17','-fPIC','-shared','-march=native','-ffp-contract=off']


def ptr(dtype,write=False):
    flags = ('C_CONTIGUOUS','ALIGNED','WRITEABLE') if write else ('C_CONTIGUOUS','ALIGNED')
    return np.ctypeslib.ndpointer(dtype=dtype,flags=flags)


@lru_cache(maxsize=1)
def build():
    # One compilation during initialization. Linux keeps the loaded object
    # mapped after the private temporary directory is released.
    with TemporaryDirectory(prefix='priorocc_motion_') as cwd:
        path = Path(cwd)/'regions.so'
        subprocess.run(['g++',*FLAGS,str(SOURCE.resolve()),'-o',str(path)],check=True)
        lib = CDLL(str(path))
    out = ptr(np.int32,True)
    lib.segments.argtypes = [ptr(np.float16),ptr(np.float32,True),out,out,out,out]
    lib.segments.restype = c_int
    lib.scatter_plan.argtypes = [ptr(np.int64),ptr(np.float64),ptr(np.float64),ptr(np.float64),
                                 c_int,c_int,out,c_int,out]
    lib.scatter_plan.restype = c_int
    return lib


def segments(packet):
    if (not isinstance(packet,np.ndarray) or packet.shape!=(200,200,25) or
            packet.dtype!=np.float16 or not packet.flags.c_contiguous):
        raise ValueError('Expected 25 adjacent observations per column')
    image = np.empty((200,200,8),'f')
    owner = np.empty((200,200),'i4')
    indices,codes = np.empty((2,N),'i4')
    active = np.zeros(1,'i4')
    n = build().segments(packet,image,owner,indices,codes,active)
    if not 0<=n<=active[0]<=N:
        raise ValueError('Invalid region input')
    return owner,image,indices[:active[0]].astype('i8'),codes[:n].astype('i8')


def regions(packet):
    owner,image,indices,cls = segments(packet)
    i,j = indices//200,indices%200
    group = owner.reshape(-1)[indices]
    xy = (np.stack([i,j],1)-99.5)*pair.CELL
    heights = packet[i,j,9:].astype(float)
    size = heights.sum(1)
    total = np.bincount(group,weights=size,minlength=len(cls))
    if (total<=0.).any():
        raise ValueError('A detected component must have positive mass')
    share = size/total[group]
    def mean(v):
        out = np.zeros((len(cls),v.shape[1]))
        np.add.at(out,group,share[:,None]*v)
        return out
    center = mean(xy)
    local = xy-center[group]
    cov = mean((local[:,:,None]*local[:,None,:]).reshape(len(i),4)).reshape(len(cls),2,2)
    cov += np.eye(2)[None]*pair.CELL**2/12.
    post = np.sqrt(pair.weights(mean(image[i,j])))
    profile = np.sqrt(pair.weights(mean(heights)))
    return pair.Parts(owner,center,cov,total,post,cls,profile,None,None,image,xy,group,share)


def describe(parts,offset,velocity,fraction):
    ids = np.rint(parts.xy/pair.CELL+99.5).astype('i8')
    use = fraction[parts.elements]>0
    label = parts.elements[use]
    where = ids[use,0]*200+ids[use,1]
    return hist.Track(where,offset[label],velocity[label],fraction[label])


def sources(now,old,edge,before,pose,gap):
    """Consistent displacement from the last two observed intervals."""
    u,idx = edge
    padded = np.zeros((len(old.size)+1,2))
    padded[:-1] = before[0]
    v = padded[idx]@pose[:2,:2].T
    speed = .5*(u+v)
    r = (2.*(u*v).sum(1)/((u*u).sum(1)+(v*v).sum(1)).clip(min=1.e-16)).clip(0.,1.)
    current = describe(now,np.zeros_like(speed),speed,r)
    keep = r>0.
    chosen = idx[keep]
    if (chosen<0).any() or len(np.unique(chosen))!=len(chosen):
        raise ValueError('Broken correspondence')
    offset = np.zeros((len(old.size),2))
    velocity = np.zeros_like(offset)
    fraction = np.zeros(len(old.size))
    offset[chosen] = (u[keep]*gap)@pose[:2,:2]
    velocity[chosen] = speed[keep]@pose[:2,:2]
    fraction[chosen] = r[keep]
    return current,describe(old,offset,velocity,fraction)


class History(link.History):
    def step(self,packet,prev2cur,gaps):
        if len(gaps)!=2 or min(gaps)<0. or (gaps[-1]==0. and gaps[0]!=0.):
            raise ValueError('Invalid history')
        if gaps[-1]==0.:
            self.clear()
        if (self.prior is None)!=(gaps[-1]==0.) or (self.edge is None)!=(gaps[0]==0.):
            raise ValueError('Missing observed history')
        now = regions(packet)
        tracks = edge = None
        if self.prior is not None:
            pose = fc.planar(prev2cur[1])
            gap = float(gaps[1])
            edge = pair.connect(pair.edges(now,self.prior,pose,gap))
            if self.edge is not None:
                tracks = sources(now,self.prior,edge,self.edge,pose,gap)
        self.prior,self.edge = now,edge
        return tracks


class Plan(NamedTuple):
    words: np.ndarray
    rows: int
    steps: int


def prepare(track,past=False):
    n = len(track.site)
    if (not isinstance(past,bool) or n>N or track.site.shape!=(n,) or track.site.dtype.kind!='i'
            or track.observed.shape!=(n,2) or track.velocity.shape!=(n,2) or track.weight.shape!=(n,)):
        raise ValueError('Incompatible motion input')
    steps = 4+int(past)
    cap = steps*(min(5*n,N)+4*n)
    data = np.empty((cap,4),'i4')
    edges = np.zeros(1,'i4')
    arrays = [np.require(a,dtype=dt,requirements=['C','A']) for a,dt in
              zip(track,('i8','f8','f8','f8'))]
    rows = build().scatter_plan(*arrays,n,int(past),data,cap,edges)
    if not (0<=rows<=cap and 0<=edges[0]<=cap-rows):
        raise ValueError('Expected sorted, unique physical motion sources with valid fractions')
    return Plan(data[:rows+int(edges[0])],rows,steps)
