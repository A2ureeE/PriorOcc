"""Lock the causal correspondences before loading any trajectory supervision."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import pair_v279 as p
cache = p.cache
require,digest,t = cache.require,cache.digest,cache.t
WORK = Path('work_dirs/v279_matches')
OUT = Path('experiment_reports/v279_matches')
ARMS = ('hard','unchecked','pair','continuous','hard3','recover','soft','appearance','semantic','both')
CUES = cache.CUES


def pair(first,second,pose,gap):
    return dict(plain=p.edges(first,second,pose,gap),strict=p.edges(first,second,pose,gap,strict=True),
                rgb=p.edges(first,second,pose,gap,appearance=True),
                prior=p.edges(first,second,pose,gap,semantic=True),
                both=p.edges(first,second,pose,gap,appearance=True,semantic=True))


def solve(here,now,old,pose):
    n = len(here.size)
    plain = now['plain']
    matched = p.connect(plain)
    if old is None:
        recent = [np.zeros_like(matched[0])]*4
    else:
        prior = p.connect(old['plain'])
        recent = [p.continuous(matched,prior,pose),p.continuous(matched,prior,pose,True),
                  p.recover(plain,old['plain'],pose),p.recover(plain,old['plain'],pose,True)]
    moves = np.stack([p.connect(now['strict'])[0],p.connect(plain,False)[0],matched[0],*recent,
                      p.connect(now['rgb'])[0],p.connect(now['prior'])[0],p.connect(now['both'])[0]])
    require(moves.shape==(len(ARMS),n,2) and np.isfinite(moves).all()
            and (np.linalg.norm(moves,axis=2)<=p.RANGE+1.e-5).all(),'Incompatible region flow')
    i,j = np.nonzero(plain.weight>0.)
    return dict(owner=here.owner,kind=p.ACTORS[here.label],flow=moves.astype('f'),
                source=i.astype(np.int32),possible=plain.velocity[i,j].astype('f'))


def files(name):
    paths = [Path(__file__),Path(cache.__file__),Path(p.__file__),cache.OUT/(name+'.json'),
             t.cache.table.ROOT/'geometry.json']
    return {str(a):digest(a) for a in paths}


def read(name,out=OUT):
    r = json.loads((out/(name+'.json')).read_text())
    require(r['files']==files(name) and r['arms']==list(ARMS) and r['cues']==list(CUES),
            'Incompatible correspondence setup')
    return r['frames']


def load(name,j,meta,work=WORK):
    path = work/name/f'{j}.npz'
    require(meta[str(j)]['sha']==digest(path),'Modified motion')
    with np.load(path,allow_pickle=False) as f:
        return {key:{field:f[key+'_'+field] for field in ('owner','kind','flow','source','possible')}
                for key in CUES}


def main(args):
    report = args.out/(args.name+'.json')
    output = args.work/args.name
    require(not report.exists() and not output.exists(),'New study only')
    data = cache.read(args.name)
    geometry = t.cache.table.open_geometry(args.name)
    require(len(data)==len(geometry['scenes']),'Incomplete observations')
    output.mkdir(parents=True)
    frames = {}
    started = time.monotonic()
    for j,r in enumerate(data):
        require(geometry['tokens'][j]==r['token'] and geometry['scenes'][j]==r['scene'],'Changed frame')
        cold = j==0 or r['scene']!=data[j-1]['scene']
        if cold:
            before = previous = None
        gap = float(geometry['gaps'][j,1])
        require((gap==0.)==cold and (before is not None)==(geometry['gaps'][j,0]>0.),'Past window error')
        raw = cache.load(args.name,j,data)
        start = time.monotonic()
        here = {k:p.regions(raw,k) for k in CUES}
        links = None
        if not cold:
            pose = t.fp.tr.fc.planar(geometry['prev2cur'][j,1])
            links = {k:pair(here[k],previous[k],pose,gap) for k in CUES}
            current = {k:solve(here[k],links[k],None if before is None else before[k],pose) for k in CUES}
            duration = time.monotonic()-start
            path = output/f'{j}.npz'
            values = {k+'_'+key:value for k,case in current.items() for key,value in case.items()}
            np.savez_compressed(path,**values)
            frames[j] = dict(sha=digest(path),seconds=duration,
                             count={k:len(v['kind']) for k,v in current.items()})
        before,previous = links,here
        if j%40==0:
            print(j,round(time.monotonic()-started,2),flush=True)
    args.out.mkdir(parents=True,exist_ok=True)
    rec = dict(files=files(args.name),frames=frames,cues=CUES,arms=ARMS)
    report.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--name',choices=['train','test'],default='train')
    parser.add_argument('--work',type=Path,default=WORK)
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args())
