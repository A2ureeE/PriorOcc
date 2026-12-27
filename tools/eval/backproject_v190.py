"""What did the labels say before a road point became visible?

Use real odometry only for post-hoc label diagnosis, never for forecasts.
Report both direct inspection of every lower source layer and an independent
backprojection of the later ground centre into the old voxel grid.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import score_v190 as score

g,stats = score.ground,score.stats
FIELDS = ('no_lower_cell','all_lower_hidden','lower_visible_air','lower_visible_car',
          'lower_stored_car','lower_stored_ground','outside','inside','same_column','same_below',
          'free','car','ground','other','seen_free','seen_car','seen_ground','seen_other',
          'same_below_free','same_below_car','same_below_ground','same_below_other',
          'same_below_seen_free','same_below_seen_car','same_below_seen_ground','same_below_seen_other')


def project(ids,start_pose,target_pose):
    xyz = np.column_stack(np.unravel_index(ids,g.GRID))
    world = g.audit.world_centres(xyz,target_pose)
    q = g.audit.grid_index(world,start_pose)
    inside = ((q>=0)&(q<g.GRID)).all(1)
    mapped = np.full(len(q),-1,np.int64)
    mapped[inside] = np.ravel_multi_index(q[inside].T,g.GRID)
    return mapped


def events(truth,mask,source,mapped):
    levels = np.arange(16)
    below = levels[None]<(source%16)[:,None]
    slab = source[:,None]//16*16+levels
    y,m = truth[slab],mask[slab]
    permitted = below&m&(y<18)
    same = (mapped//16)==(source//16)
    lower = same&(mapped<source)
    inside = mapped>=0
    x = truth[mapped.clip(min=0)]
    air,car,ground = x==17,x==4,(x>=11)&(x<=14)
    other = ~air&~car&~ground
    seen = mask[mapped.clip(min=0)]&(x<18)
    data = [~below.any(1),below.any(1)&~permitted.any(1),
            (permitted&(y==17)).any(1),(permitted&(y==4)).any(1),
            (below&(y==4)).any(1),(below&(y>=11)&(y<=14)).any(1),
            ~inside,inside,same,lower]
    for valid in (inside,inside&seen,lower,lower&seen):
        data.extend(valid&flag for flag in (air,car,ground,other))
    return np.stack(data,axis=1)


def phase_data(root,work,phase):
    records,sites = score.sites(root,work/'v190_sites',phase)
    _,_,_,e,_ = g.load(phase)
    labels = {i:q.numpy().ravel() for i,q in e.labels.items()}
    visible = {i:q.numpy().ravel() for i,q in e.masks.items()}
    by = {}
    for row in records:
        if row['kind']!='departed' or not row['supported_ground']:
            continue
        u,t = row['start'],row['target_frame']
        q = score.selection(row)
        x = np.flatnonzero(sites['visible'][q]&sites['support'][q])+q.start
        src = sites['source'][x]
        origin = project(sites['ground'][x],e.pose[u],e.pose[t])
        data = events(labels[u],visible[u],src,origin)
        missing = sites['prior_ground'][x]<0
        if not np.array_equal(missing,~data[:,FIELDS.index('lower_stored_ground')]):
            raise ValueError('Inconsistent lower surface')
        seen = sites['prior_visible'][x]==1
        for name in (('source','same_target') if row['common_target'] else ('source',)):
            for pop,keep in (('all',np.ones(len(x),bool)),('prior_missing',missing),
                             ('prior_masked',~missing&~seen),('prior_visible',seen)):
                if not keep.any():
                    continue
                for scope in ('all',row['scene']):
                    key = (phase,name,(t-u)*.5,pop,scope)
                    by.setdefault(key,np.zeros(len(FIELDS)+1,np.int64))
                    by[key] += np.r_[keep.sum(),data[keep].sum(0)]
    for key,value in sorted(by.items()):
        a = dict(zip(FIELDS,value[1:]))
        if (a['outside']+a['inside']!=value[0] or
            sum(a[v] for v in ('free','car','ground','other'))!=a['inside'] or
            sum(a['same_below_'+v] for v in ('free','car','ground','other'))!=a['same_below']):
            raise ValueError('Non-exhaustive earlier labels')
        yield (*key,*value)


def run(root,work):
    output = root/'previous'
    if output.exists():
        raise FileExistsError(output)
    rows = []
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,score.__file__)}
    for phase in ('train','dev'):
        rows.extend(phase_data(root,work,phase))
        info = root/phase/'run.json'
        inputs[str(info)] = stats.digest(info)
    output.mkdir(parents=True)
    file = output/'ground_before.csv'
    stats.write(file,('phase','origin','gap','population','scope','columns',*FIELDS),rows)
    manifest = dict(inputs=inputs,outputs={file.name:stats.digest(file)},threads=torch.get_num_threads())
    (output/'run.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('checked',len(rows),'prior-label groups')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--workspace',type=Path,default=Path('work_dirs'))
    opts = cli.parse_args()
    g.m.initialize(0)
    torch.set_num_interop_threads(1)
    run(opts.root,opts.workspace)
