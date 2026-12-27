"""Apply the four learned continuation terms and one ring of weak motion sites."""
from ctypes import CDLL,c_int
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from tools.eval import compact_v293 as fast, enlarge_v295 as reference

SOURCE = Path(__file__).with_suffix('.cpp')
N = fast.N


@lru_cache(maxsize=1)
def build():
    with TemporaryDirectory(prefix='priorocc_halo_') as cwd:
        path = Path(cwd)/'halo.so'
        subprocess.run(['g++',*fast.FLAGS,str(SOURCE.resolve()),'-o',str(path)],check=True)
        lib = CDLL(str(path))
        ptr = fast.ptr
        lib.halo.argtypes = [ptr('i8'),ptr('f8'),ptr('f2'),c_int,ptr('i8',True),ptr('i8',True)]
        lib.halo.restype = c_int
        return lib


def expand(track,packet,verify=False):
    n = len(track.site)
    if (packet.shape!=(200,200,25) or packet.dtype!=np.float16 or not packet.flags.c_contiguous
            or n>N or track.site.shape!=(n,) or track.site.dtype.kind!='i' or track.weight.shape!=(n,)
            or track.velocity.shape!=(n,2) or track.observed.shape!=(n,2)):
        raise ValueError('Unregistered motion packet')
    limit = min(9*n,N)
    out,src = np.empty((2,limit),'i8')
    ids = np.require(track.site,dtype='i8',requirements=['C','A'])
    r = np.require(track.weight,dtype='f8',requirements=['C','A'])
    used = build().halo(ids,r,packet,n,out,src)
    if not n<=used<=limit:
        raise ValueError('Invalid or duplicate motion source')
    idx = src[:used]
    result = type(track)(out[:used],track.observed[idx],track.velocity[idx],track.weight[idx])
    if verify:
        targets,donors = reference.candidates(track.site,packet[:,:,0].reshape(-1)!=0)
        check = reference.append(track,targets,donors,track.weight[donors])
        for expected,actual in zip(check,result):
            np.testing.assert_array_equal(expected,actual)
    return result


def features(track,gap):
    if not .1<gap<2.:
        raise ValueError('Need the last measured interval')
    r = track.weight
    v = np.linalg.norm(track.velocity,axis=1)*gap
    d = v/(.4+v)
    return np.stack([np.ones_like(r),2*r-1.,d,d*(2*r-1.)],1).astype('f')


def continuation(track,gap,weight):
    if weight.shape!=(4,) or not np.isfinite(weight).all():
        raise ValueError('Unverified motion function')
    factor = np.exp(np.clip(features(track,gap)@weight,-12.,12.))
    r = track.weight
    return track._replace(weight=np.clip(r*factor/((1.-r)+r*factor),0.,1.))


def select(tracks,packet,previous,gap,weight,verify=False):
    if tracks is None:
        return None
    fresh = continuation(tracks[0],gap,weight)
    return expand(fresh,packet,verify),expand(tracks[1],previous,verify)
