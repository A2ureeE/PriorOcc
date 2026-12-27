"""Frozen v210 geometry on both v196 cubic_bgr students, full four-scene CPU stream."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v216 as camera
from tools.eval import inspect_v210 as study
from tools.eval import audit_path_motion as boxes
from tools.eval import camera_swap_v144 as memory

stats,api,ar = camera.stats,camera.motion,camera.ar
prior,flow,surface = study.prior,study.flow,study.surface
ARMS = ('still','geometry','reverse','unsigned','v202','skip_low','empty_source','current_world')
KEY = ('scene','anchor','step')
EVENT = (*KEY,'track','cls','kind','entered','vacated','target','columns')
MEASURE = study.MEASURE
GROUND = (*KEY,'track','kind','columns')
CLOCK = ('image_ms','encode_ms','link_ms','plans_ms','input_count','moving_count','prior_count')
ACTIONS = tuple(f'{name}_{q}' for name in ARMS[1:] for q in ('a','b'))


def route(x,old,view,t,k):
    """Freeze every intervention before all mask, label and annotation access."""
    cover = api.move(x,old,view,t,k)
    reverse = api.move(x,old,view,t,k,direction='reverse')
    unsigned = api.move(x,old,view,t,k,direction='unsigned')
    v = flow.View(*view[:3],len(view.velocity),view.age)
    control = flow.plan(x,v,k,True)
    full = surface.candidates(x,control,True)
    moved = surface.ledger(x,full)
    ref = surface.observed(old,api._lookup(torch.arange(40000),t),moved.ids)
    canonical = surface.compose(moved,'history_both',ref)
    if not torch.equal(cover.index,canonical[0]) or not torch.equal(cover.values,canonical[1]):
        raise ValueError('Frozen v210 action changed')
    masked = surface.ledger(x,study.limit(x,full,'skip_low'))
    skip = api.Patch(*surface.compose(masked,'history_both',ref))
    abandoned = api.Patch(*surface.compose(moved,'target_surface'))
    v202 = api.Patch(*flow.patch(x,control,'forward'))
    if not all(np.isclose(p.info['debit'],cover.info['debit'],rtol=1.e-5,atol=1.e-5)
               for p in (reverse,unsigned,abandoned)):
        raise ValueError('Unequal direction or exposure budget')
    return dict(geometry=cover,reverse=reverse,unsigned=unsigned,v202=v202,skip_low=skip,
                empty_source=abandoned,current_world=cover)


def plan(now,old,pose,dt,current,previous):
    a,b = api.link(current,previous,pose,dt)
    t = monotonic()
    results = {}
    for k in (1,2):
        x = route(now,old,a,pose,k)
        y = route(old,now,b,np.linalg.inv(pose),k) if k==1 else {}
        results[k] = {name:(x[name],None if name=='current_world' else y.get(name))
                      for name in ARMS[1:]}
    return results,t,int(a.velocity.ne(0).any(1).sum())


def score_support(pack,data,groups,sites):
    """These annotations define scoring groups only, independently of predictions."""
    labels,masks = {},{}
    files = {i:Path(pack['gt_paths'][i]) for i in data.ids}
    memory.load_targets(files,data.ids,labels,masks)
    e = boxes.Strata(pack,data.ids,labels,masks)
    scope = SimpleNamespace(strata=e,pack=pack)
    ground = prior.ground
    relevant = [r for r in groups if r['supported_ground']]
    witness = ground.body_indices(relevant,sites,e)
    jobs = defaultdict(list)
    anchors = {data.ids[j] for j in data.anchors}
    for j,r in enumerate(groups):
        if not r['supported_ground']:
            continue
        s = ground.selection(r)
        q = np.flatnonzero(sites['visible'][s]&sites['support'][s])+s.start
        loc = sites['ground'][q],witness[q]
        i,k = r['start'],r['step']
        if (len(q)!=r['supported_ground'] or min(loc[1])<0 or i not in anchors
            or i+k!=r['target_frame'] or pack['scenes'][i]!=r['scene']):
            raise ValueError('Ground event support changed')
        item = (j,r['scene'],i,k,r['track'],'source',r['kind'],len(q))
        jobs[i,k].append((item,loc))
    return scope,jobs,files


def layer_scores(truth,pred,masks):
    if len(ARMS)!=len(study.ARMS) or len(pred)!=len(ARMS):
        raise ValueError('Unexpected number of intervention rows')
    return study.effects(truth,pred,masks)


def scores(key,truth,pred,areas,events,departed,positions):
    for token,cls,kind,pos,neg in areas:
        p,b = departed.get(token,(np.empty(0,dtype=int),np.empty(0,dtype=int)))
        fields = [len(pos) if len(neg) else 0,len(neg),0 if len(neg) else len(pos),len(p)]
        entry = (pred[:,pos]==cls).sum(1)
        stale = (pred[:,neg]!=17).sum(1)
        floor,clear = pred[:,p]==truth[p],pred[:,b]==17
        values = np.stack([entry,stale,floor.sum(1),clear.sum(1),(floor&clear).sum(1)],1)
        yield 'tracks',(*key,token,cls,kind,*fields,*values.ravel())
    for item,(lower,upper) in events:
        p,r = np.searchsorted(positions,lower),np.searchsorted(positions,upper)
        if (not surface.ground_type(truth[p]).all() or
            not np.all(truth[r]==(17 if item[-2]=='departed' else 4))):
            raise ValueError('Inconsistent witnessed body')
        hit = pred[:,p]==truth[p]
        body = pred[:,r]==truth[r]
        values = np.stack([hit.sum(1),body.sum(1),(hit&body).sum(1)],1)
        yield 'ground',(*key,item[4],item[-2],len(p),*values.ravel())


def score_frame(scope,model,ref,key,pair,odom,patches,jobs,storage,levels):
    scene,i,k = key
    if k:
        truth,selected,areas = study.fit.targets(scope,i,k)
    else:
        visible = scope.strata.masks[i].flatten()
        grid = scope.strata.labels[i].flatten()
        selected = (visible&(grid<18)).nonzero().flatten()
        truth,areas = grid[selected].numpy(),[]
    ix = selected.numpy()
    table = ar.fp.indices(odom,k,200,200,'cpu')
    result = camera.readout(model.head,pair,table,k,ix,patches)
    if not patches:
        result = dict.fromkeys(ARMS,result['still'])
    if tuple(result)!=ARMS or (k==2 and not np.array_equal(result['geometry'],result['current_world'])):
        raise ValueError('Changed inactive method')
    pred = np.stack([result[name] for name in ARMS])
    desired = ref.pop(key)
    for name,x in zip(ARMS,pred):
        cm = camera.counts(truth,x)
        if name=='still':
            if not np.array_equal(desired.sum(1),cm.sum(1)):
                raise ValueError('GPU truth counts or token mismatch')
            storage['parity'].append((*key,len(ix),int(abs(cm-desired).sum()//2)))
        storage['counts'].append((*key,name,*cm.ravel()))
    events = jobs.pop((i,k),())
    masks,_,departed = study.strata(truth,ix,areas,events)
    for layer,totals in layer_scores(truth,pred,masks).items():
        levels[scene,k,layer] += totals
    for name,row in scores(key,truth,pred,areas,events,departed,ix):
        storage[name].append(row)


@torch.inference_mode()
def run(root,seed,pack,data,scope,jobs,files):
    out = root/f'seed_{seed}'
    if out.exists():
        raise FileExistsError(out)
    start = monotonic()
    model,meta,sources = camera.restore(seed)
    original = camera.controls(data,seed)
    probe = root/'probe'/f'seed_{seed}'
    tested = json.loads((probe/'run.json').read_text())
    if (tested['checkpoint']!=meta['sha256'] or tested['threads']!=1 or
        stats.digest(probe/'parity.csv')!=tested['table'] or
        any(stats.digest(Path(p))!=h for p,h in tested['inputs'].items())):
        raise ValueError('Changed CPU reference check')
    modules = (__file__,camera.__file__,camera.camera.__file__,api.__file__,api.shape.__file__,
               camera.driver.__file__,camera.training.__file__,ar.adapter.__file__,ar.core.__file__,
               ar.fp.__file__,study.__file__,flow.__file__,surface.__file__,prior.ground.__file__,
               boxes.__file__,study.fit.__file__,study.fit.audit.__file__)
    sources = (*sources,*modules,camera.REFERENCE/'counts.csv.gz',probe/'run.json',
               camera.camera.CACHE/'inputs.json',ar.MANIFEST,Path('experiment_reports/v190/dev/run.json'))
    inputs = {str(p):stats.digest(Path(p)) for p in (*sources,*files.values())}
    storage = defaultdict(list)
    levels = defaultdict(lambda:np.zeros((len(ARMS),len(study.COUNTS)),np.int64))
    state,last = None,None
    jobs = dict(jobs)
    for j,i in enumerate(data.ids):
        scene = data.scenes[j]
        if scene!=last:
            state,last = None,scene
        batch = camera.window(data,j)
        clock = monotonic()
        now,odom,pose,dt = camera.infer(model,batch)
        first = monotonic()
        current = api.encode(now)
        second = monotonic()
        pair = (state[0] if state is not None else torch.zeros_like(now),now)
        active = j in data.anchors
        plans = {}
        if active:
            if state is None or state[2]!=i-1:
                raise ValueError('Missing anonymous visual history')
            tick = monotonic()
            plans,linked,n = plan(now,state[0],pose,dt,current,state[1])
            done = monotonic()
            costs = tuple(1000*x for x in (first-clock,second-first,linked-tick,done-linked))
            size = current.part.count,n,state[1].part.count
            for k,q in plans.items():
                amount = tuple(0. if p is None else p.info['debit'] for name in ARMS[1:] for p in q[name])
                storage['timing'].append((scene,i,k,*costs,*size,*amount))
        for k in range(5 if active else 1):
            score_frame(scope,model,original,(scene,i,k),pair,odom,plans.get(k,{}),jobs,storage,levels)
        state = now,current,i
        del pair,plans,batch
        if (j+1)%12==0:
            memory.release_memory()
            print('cubic_bgr',seed,j+1,scene,round(monotonic()-start,1),round(memory.memory_mib(),1),flush=True)
    if (original or jobs or len(storage['counts'])!=714*len(ARMS) or len(storage['timing'])!=276 or
        Counter(r[2] for r in storage['parity'])!=stats.COVERAGE):
        raise ValueError('Incomplete forecast stream')
    pilot = {(int(r['anchor']),int(r['step'])):int(r['cuda_count_distance'])
             for r in stats.read(probe/'parity.csv')}
    if len(pilot)!=7 or any(pilot.get((i,k),err)!=err for s,i,k,n,err in storage['parity']):
        raise ValueError('CPU probe did not reproduce')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',(*KEY,'method',*stats.CM),storage['counts'])
    stats.write(out/'parity.csv',(*KEY,'visible','cuda_count_distance'),storage['parity'])
    stats.write(out/'timing.csv.gz',(*KEY,*CLOCK,*ACTIONS),storage['timing'])
    stats.write(out/'tracks.csv.gz',(*EVENT,*(a+'_'+b for a in ARMS for b in MEASURE)),storage['tracks'])
    stats.write(out/'ground.csv.gz',(*GROUND,*(a+'_'+b for a in ARMS for b in ('hit','body','joint'))),
                storage['ground'])
    rows = ((*key,name,*x) for key,terms in sorted(levels.items()) for name,x in zip(ARMS,terms))
    stats.write(out/'layers.csv.gz',('scene','step','layer','method',*study.COUNTS),rows)
    info = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                seed=seed,checkpoint=meta['sha256'],windows=len(data.ids),anchors=len(data.anchors),
                records=len(storage['tracks']),surfaces=len(storage['ground']),threads=torch.get_num_threads(),
                seconds=monotonic()-start,peak_mib=memory.memory_mib())
    (out/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('verified',seed,len(storage['tracks']),len(storage['ground']),round(info['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v216'))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    camera.initialize()
    pack,data = camera.windows()
    groups,x = prior.ground.sites(Path('experiment_reports/v190'),Path('work_dirs/v190_sites'),'dev')
    scope,jobs,files = score_support(pack,data,groups,x)
    for seed in opt.seeds:
        run(opt.root,seed,pack,data,scope,jobs,files)
