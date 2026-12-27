"""Link a previous and current foreground support to one world trajectory."""
from argparse import ArgumentParser
from pathlib import Path
from typing import NamedTuple
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import link_v284 as link, move_v280 as previous

cache,flow,fc = previous.cache,previous.flow,previous.fc
require,digest = previous.require,previous.digest
ROOT = Path('work_dirs/v285_routes')
OUT = Path('experiment_reports/v285_routes')


class Track(NamedTuple):
    site: np.ndarray
    observed: np.ndarray  # displacement to the current time in this source's coordinates
    velocity: np.ndarray  # uncontracted metres/s
    weight: np.ndarray    # direction and magnitude agreement


def describe(owner,offset,speed,reliability):
    cols = owner.ravel()
    idx = np.flatnonzero((cols>=0)&(np.pad(reliability,(0,1))[cols]>0))
    group = cols[idx]
    return Track(idx,offset[group],speed[group],reliability[group])


def track(now,old,edge,before,pose,gap):
    """Return matching subsets in present and previous ego coordinates."""
    if (edge[0].shape!=(len(now.size),2) or edge[1].shape!=(len(now.size),)
            or before[0].shape!=(len(old.size),2) or pose.shape!=(3,3) or not .1<gap<2.):
        raise ValueError('Unregistered motion')
    u,idx = edge
    v = np.pad(before[0],((0,1),(0,0)))[idx]@pose[:2,:2].T
    w = .5*(u+v)
    r = (2.*(u*v).sum(1)/((u*u).sum(1)+(v*v).sum(1)).clip(min=1.e-16)).clip(0.,1.)
    current = describe(now.owner,np.zeros_like(w),w,r)
    keep = np.flatnonzero(r>0.)
    chosen = idx[keep]
    require((chosen>=0).all() and len(np.unique(chosen))==len(chosen),'Correspondence not one-to-one')
    offset = np.zeros((len(old.size),2))
    speed = np.zeros_like(offset)
    weight = np.zeros(len(old.size))
    offset[chosen] = (u[keep]*gap)@pose[:2,:2]
    speed[chosen] = w[keep]@pose[:2,:2]
    weight[chosen] = r[keep]
    past = describe(old.owner,offset,speed,weight)
    return current,past


def files(name):
    deps = [Path(m.__file__) for m in (cache,flow,link,previous,link.pair,fc)]
    deps += [cache.OUT/(name+'.json'),flow.OUT/(name+'.json'),Path(__file__)]
    return {str(f):digest(f) for f in deps}


def read(name,out=OUT):
    info = json.loads((out/(name+'.json')).read_text())
    require(info['inputs']==files(name),'Changed motion')
    return info['frames']


def load(name,j,frames,root=ROOT):
    path = root/name/(str(j)+'.npz')
    require(digest(path)==frames[str(j)]['sha'],'Changed endpoints')
    with np.load(path,allow_pickle=False) as f:
        return tuple(Track(*(f[l+'_'+key] for key in Track._fields)) for l in ('current','past'))


def make(name):
    geometry = previous.t.cache.table.open_geometry(name)
    data,motions = cache.read(name),flow.read(name)
    h = link.History()
    frames = {}
    folder,path = ROOT/name,OUT/(name+'.json')
    require(not folder.exists() and not path.exists(),'New study required')
    folder.mkdir(parents=True)
    for j,item in enumerate(data):
        packet = link.reference(cache.load(name,j,data))
        g = geometry['gaps'][j]
        steps = geometry['prev2cur'][j]
        old,before = h.prior,h.edge
        velocity = h.consume(packet,steps,g)
        if velocity is None:
            continue
        now,past = track(h.prior,old,h.edge,before,fc.planar(steps[1]),float(g[1]))
        check = np.zeros_like(velocity).reshape(-1,2)
        check[now.site] = now.velocity*now.weight[:,None]
        np.testing.assert_array_equal(check.reshape(velocity.shape),velocity)
        raw = flow.load(name,j,motions)['raw']
        np.testing.assert_array_equal(velocity,previous.unpack({'raw':raw},'raw','continuous'))
        trial = {label+'_'+key:val for label,row in [('current',now),('past',past)]
                 for key,val in row._asdict().items()}
        target = folder/(str(j)+'.npz')
        np.savez_compressed(target,**trial)
        frames[j] = dict(token=item['token'],sha=digest(target),here=len(now.site),past=len(past.site))
    require(len(frames)==len(data)-2*len(set(geometry['scenes'])),'Broken history windows')
    OUT.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(inputs=files(name),frames=frames),indent=2,allow_nan=False)+'\n')
    print(name,len(frames),sum(x['here'] for x in frames.values()),sum(x['past'] for x in frames.values()))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    for name in parser.parse_args().names:
        make(name)
