"""Score v198 after a causal readout. No truth flows into movement or reveal."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import record_v198 as record
from tools.eval import reveal_v198 as reveal
from tools.eval import score_v190 as score

g,stats = score.ground,score.stats
ARMS = ('still','short',*reveal.RULES)
BOUNDS = ('oracle_allowed','oracle_permitted_column','oracle_any_release','oracle_any_outgoing')
FRAME = ('scene','anchor','step')
ACTIONS = ('touched','outgoing','incoming','overlap','both_voxel','vacated','remains_after_vacancy',
       'received_after_vacancy','eligible','exposure','semantic','layer_available',
       'permitted_voxels','true_air','oracle_exposure','oracle_semantic','oracle_layer',
       'oracle_any_wrong_floor','oracle_unrestricted','oracle_same_licence','oracle_car_locked',
       'oracle_receipt_locked','oracle_existing_any','visible_changed','visible_checked',
       *reveal.RULES,'readout_ms')
AREAS = ('all','ground','air','car','pedestrian','outgoing','incoming','overlap','same_voxel',
         'remains','vacated','eligible','static','parked','stopped','entered','old_body','target')
IMPACT = ('voxels','changed','corrected','damaged','other_change','new_ground','new_air_error',
          'removed_car','still_hits','short_hits','arm_hits')
FLOOR = ('columns','released','eligible','exposure','semantic','layer','oracle_exposure','oracle_semantic',
         'oracle_layer','oracle_same_licence','oracle_car_locked','oracle_receipt_locked',
         'history_available','history_same','ring_same','changed','hit','body','joint',
         'corrected','damaged','both_corrected','both_damaged')
PREFIX = (*FRAME,'kind','track','group','origin','method')


def checked(folder):
    p = folder/'run.json'
    info = json.loads(p.read_text())
    if (info['threads']!=1 or any(stats.digest(Path(k))!=v for k,v in info['inputs'].items()) or
        any(stats.digest(folder/k)!=v for k,v in info['outputs'].items())):
        raise ValueError('Changed input '+str(folder))
    return info


def matched(folder,seed):
    motion = folder/f'seed_{seed}'
    info = checked(motion)
    if info['windows']!=276 or info['seed']!=seed:
        raise ValueError('Incomplete control actions')
    rows = {}
    for r in stats.read(motion/'actions.csv'):
        i,k = int(r['anchor']),int(r['step'])
        if (i,k) in rows or k not in (1,2):
            raise ValueError('Invalid movement frame')
        rows[i,k] = r
    if len(rows)!=276:
        raise ValueError('Incomplete movement frame index')
    return info,rows


def read_replay(root,seed):
    folder = root/'replay'/f'seed_{seed}'
    info = json.loads((folder/'run.json').read_text())
    path = folder/'frames.csv'
    verified = checked(root/'scores'/f'seed_{seed}')
    if (info['seed']!=seed or stats.digest(path)!=info['frames'] or
        info['visible_support']!=verified['visible_support'] or
        info['support']!=verified['full_v169_support'] or
        any(stats.digest(Path(k))!=v for k,v in info['inputs'].items())):
        raise ValueError('Original prediction cache has changed')
    return info,{int(r['anchor']):r for r in stats.read(path)}


def action(data,reference,world):
    before,after = data['labels']
    col = data['columns']
    if (not np.array_equal(world[col],data['source']) or (world[col]<0).any()
        or before.shape!=(len(col),16) or not (np.diff(col)>0).all()):
        raise ValueError('Wrong motion origin')
    tic = monotonic()
    gate,out = reveal.readout(before,after,*(data[k] for k in ('debit','arrival','old','old_ground','ring')))
    elapsed = (monotonic()-tic)*1.e3
    both = (data['debit']>0)&(data['arrival']>0)
    n = (len(col),gate.out.sum(),gate.received.sum(),(gate.out&gate.received).sum(),both.sum())
    if any(a!=int(reference[k]) for k,a in zip(ACTIONS,n)):
        raise ValueError('Action mismatch')
    for name,x in out.items():
        changed = x!=after
        permitted = gate.semantic if name=='reclass' else gate.layer if name=='layer' else gate.exposure
        if (np.any(changed&~permitted) or np.any(changed.sum(1)>1) or
            np.any(changed&~reveal.ground(x)) or np.any(changed&(after==4))):
            raise ValueError('Readout changed protected sites')
    return gate,out,n,elapsed


def join(data,original,truth,mask,gate,out,counts,elapsed):
    """Rows are already fully predicted before GT sites or labels are inspected."""
    col = data['columns']
    touched = col[:,None]*16+np.arange(16)
    valid = np.flatnonzero(mask&(truth<18))
    which = np.full(len(truth),-1,np.int32)
    which[valid] = np.arange(len(valid),dtype=np.int32)
    stored = which[touched]
    seen = stored>=0
    ix = stored[seen]
    if (original.shape!=(2,len(valid)) or not np.array_equal(data['labels'][:,seen],original[:,ix])
        or (original[0]!=original[1]).sum()!=(original[0,ix]!=original[1,ix]).sum()):
        raise ValueError('Touched predictions differ from frozen v174')
    y = truth[touched]
    after = data['labels'][1]
    wrong = seen&reveal.ground(y)&(y!=after)
    unseen_car = gate.vacated&gate.remains
    receipt = gate.vacated&gate.received
    def possible(sites):
        return int((wrong&sites).any(1).sum())
    details = (*counts,gate.vacated.sum(),unseen_car.sum(),receipt.sum(),gate.eligible.sum(),
         gate.exposure.any(1).sum(),gate.semantic.any(1).sum(),gate.layer.any(1).sum(),
         (gate.layer&seen).sum(),(gate.layer&seen&(y==17)).sum(),
         *(possible(z) for z in (gate.exposure,gate.semantic,gate.layer,
           gate.eligible[:,None],gate.out[:,None],gate.vacated[:,None],unseen_car[:,None],receipt[:,None],
           gate.semantic|gate.layer)),
         int((original[0]!=original[1]).sum()),len(ix),
         *(int((z!=after).sum()) for z in out.values()),elapsed)
    assert len(details)==len(ACTIONS)
    # Carry untouched frame cells bit for bit. Only sparse deltas can alter
    # an all-scene score. Also retain unknowns for exact event lookup.
    prediction = np.full((len(ARMS),len(truth)),255,np.uint8)
    prediction[0,valid] = original[0]
    prediction[1:,valid] = original[1]
    for j,x in enumerate(out.values(),2):
        prediction[j,touched[seen]] = x[seen]
    return prediction,details,valid


def upper_bounds(truth,mask,data,gate,cm):
    """Privileged performance ceilings. Never mixed with predictions.

    Give the correct label at every affected true ground cell, even if
    more than one per pillar. Fixing errors cannot reduce any class IoU.
    """
    ids = data['columns'][:,None]*16+np.arange(16)
    short = data['labels'][1]
    y = truth[ids]
    missed = mask[ids]&reveal.ground(y)&(short!=y)
    for name,allowed in zip(BOUNDS,(gate.layer|gate.semantic,gate.eligible[:,None],
                                  gate.vacated[:,None],gate.out[:,None])):
        good = allowed&missed
        corrected = cm.copy()
        np.add.at(corrected,(y[good],short[good]),-1)
        np.add.at(corrected,(y[good],y[good]),1)
        if (corrected<0).any() or not np.array_equal(cm.sum(1),corrected.sum(1)):
            raise ValueError('Unsupported oracle correction')
        yield name,corrected


def regions(e,i,t,valid,truth,gate,data):
    y = truth[valid]
    yield 'all',valid
    for name,keep in (('ground',reveal.ground(y)),('air',y==17),('car',y==4),('pedestrian',y==7)):
        yield name,valid[keep]
    col = data['columns']
    mask = np.zeros(len(truth),bool)
    mask[valid] = True
    centres = col[:,None]*16+np.arange(16)
    both = (data['debit']>0)&(data['arrival']>0)
    for name,keep in (('outgoing',gate.out),('incoming',gate.received),('overlap',gate.out&gate.received),
                     ('same_voxel',both),('remains',gate.remains),('vacated',gate.vacated),
                     ('eligible',gate.eligible)):
        ids = centres[keep].reshape(-1)
        yield name,ids[mask[ids]]
    tracks = defaultdict(list)
    for token,c,status,kind,ids in e.subsets(i,t):
        if c!=4:
            continue
        if kind=='target':
            tracks['target'].append(ids)
            if g.replay.stationary(e.box[i].get(token),e.box[t][token],token in e.tracks(i)):
                tracks['static'].append(ids)
                tracks[status].append(ids)
        elif status=='moving' and kind in ('entered','vacated'):
            tracks['entered' if kind=='entered' else 'old_body'].append(ids)
    for name in ('static','parked','stopped','entered','old_body','target'):
        values = tracks[name]
        yield name,np.unique(np.concatenate(values)) if values else np.empty(0,np.int64)


def effects(area,ids,truth,prediction):
    y = truth[ids]
    z = prediction[:,ids]
    if ((z>17).any() or (y>17).any() or (area in ('target','static','parked','stopped','entered')
            and (y!=4).any()) or (area=='old_body' and (y!=17).any())):
        raise ValueError('Misaligned visible region')
    ref = z[1]
    good = ref==y
    frozen = int((z[0]==y).sum())
    for name,x in zip(ARMS,z):
        change = x!=ref
        correct = x==y
        fixed,broken = change&correct,change&good
        if name in reveal.RULES and area in ('incoming','overlap','same_voxel','remains') and change.any():
            raise ValueError('Collision or survivor changed')
        yield (area,name,len(ids),change.sum(),fixed.sum(),broken.sum(),(change&~correct&~good).sum(),
              (change&reveal.ground(x)&~reveal.ground(ref)).sum(),(change&(y==17)&(x!=17)).sum(),
              (change&(ref==4)).sum(),frozen,good.sum(),correct.sum())


def sites_in_events(r,x,body,gate,data,prediction,truth):
    a = score.selection(r)
    ids = np.flatnonzero(x['visible'][a]&x['support'][a])+a.start
    floor,witness = x['ground'][ids],body[ids]
    y,b = truth[floor],truth[witness]
    if (np.any(witness<0) or np.any(y!=x['label'][ids]) or
        np.any(b!=(17 if r['kind']=='departed' else 4)) or
        (prediction[:,floor]>17).any() or (prediction[:,witness]>17).any()):
        raise ValueError('Unscored ground event')
    locate = np.full(40000,-1,np.int32)
    locate[data['columns']] = np.arange(len(data['columns']))
    col,z = locate[floor//16],floor%16
    def gather(value):
        rows = np.flatnonzero(col>=0)
        selected = col[rows]
        found = np.zeros(len(col),bool)
        found[rows] = value[selected,z[rows]] if value.ndim==2 else value[selected]
        return found
    released,eligible = gather(gate.vacated),gather(gate.eligible)
    exposure,semantic,layer = (gather(v) for v in (gate.exposure,gate.semantic,gate.layer))
    wrong = prediction[1,floor]!=y
    history = data['old']
    prior = reveal.ground(history)&~(history==4).any(1,keepdims=True)
    old_same,ring_same = np.zeros(len(col),bool),np.zeros(len(col),bool)
    keep = col>=0
    old_same[keep] = history[col[keep],z[keep]]==y[keep]
    ring_same[keep] = data['ring'][col[keep],z[keep],y[keep]-11]>=9
    available = eligible&gather(prior)
    indicators = [released,eligible,exposure,semantic,layer,exposure&wrong,semantic&wrong,layer&wrong,
        released&wrong,released&wrong&gather(gate.remains),released&wrong&gather(gate.received),
        available,available&old_same,eligible&ring_same]
    pre = (len(ids),*(v.sum() for v in indicators))
    base = ~wrong&(prediction[1,witness]==b)
    for arm,pred in zip(ARMS,prediction):
        hit,cleared = pred[floor]==y,pred[witness]==b
        joint = hit&cleared
        count = ((pred[floor]!=prediction[1,floor]).sum(),hit.sum(),cleared.sum(),joint.sum(),
                 (hit&wrong).sum(),(~hit&~wrong).sum(),(joint&~base).sum(),(~joint&base).sum())
        if len(pre)+len(count)!=len(FLOOR):
            raise ValueError('Bad floor counts')
        yield arm,(*pre,*count)


def run(root,work,study,seed):
    folder = root/'scores'/f'seed_{seed}'
    if folder.exists():
        raise FileExistsError(folder)
    tic = monotonic()
    a,targets = matched(root/'movement',seed)
    original,refs = read_replay(study,seed)
    if original['checkpoint']!=a['checkpoint']:
        raise ValueError('Different student')
    pack,ids,anchors,e,_ = g.load('dev')
    groups,x = score.sites(study,work/'v190_sites','dev')
    scheduled = score.schedule(groups,anchors,pack['scenes'])
    body = score.body_indices(groups,x,e)
    reference = study.parent/'v174'/'reflect'
    cm,_,sources = record.old.source_counts(reference,seed,a['checkpoint'])
    actions,impact,floors,hist = [],[],[],[]
    for i in sorted(anchors):
        archive = work/'v198_movement'/f'seed_{seed}'/f'{i}.npz'
        replay = work/'v190_replay'/f'seed_{seed}'/f'{i}.npz'
        if (any(stats.digest(archive)!=targets[i,k]['archive'] for k in (1,2)) or
            stats.digest(replay)!=refs[i]['archive']):
            raise ValueError('Changed frame cache')
        with np.load(archive,allow_pickle=False) as f, np.load(replay,allow_pickle=False) as saved:
            for k in (1,2):
                t = i+k
                key = (pack['scenes'][i],i,k)
                data = {name[:-2]:f[name] for name in f.files if name.endswith('_'+str(k))}
                gate,out,n,elapsed = action(data,targets.pop((i,k)),saved[f'world_{k}'])
                truth,mask = e.labels[t].numpy().ravel(),e.masks[t].numpy().ravel()
                pred,details,valid = join(data,saved[f'labels_{k}'],truth,mask,gate,out,n,elapsed)
                actions.append((*key,*details))
                result = record.tp.confusion(truth[valid],pred[:,valid].astype(np.int64))
                for j,arm in enumerate(ARMS):
                    if j<2 and not np.array_equal(result[j],cm[key[0],i,t,k,record.old.OUTPUTS[j]]):
                        raise ValueError('Changed full-frame control')
                    hist.append((*key,arm,*result[j].ravel()))
                for arm,matrix in upper_bounds(truth,mask,data,gate,result[1]):
                    hist.append((*key,arm,*matrix.ravel()))
                for area,q in regions(e,i,t,valid,truth,gate,data):
                    impact.extend((*key,*r) for r in effects(area,q,truth,pred))
                for (origin,h),jobs in scheduled[i,k].items():
                    if origin=='before' or k!=h:
                        raise ValueError('Wrong event time')
                    for j in jobs:
                        r = groups[j]
                        if not r['supported_ground']:
                            continue
                        for name,counts in sites_in_events(r,x,body,gate,data,pred,truth):
                            floors.append((*key,r['kind'],r['track'],j,origin,name,*counts))
    if targets or len(actions)!=276 or len(impact)!=len(actions)*len(AREAS)*len(ARMS):
        raise ValueError('Unmatched events')
    folder.mkdir(parents=True)
    for name,fields,rows in (('actions.csv',(*FRAME,*ACTIONS),actions),
         ('impact.csv.gz',(*FRAME,'area','method',*IMPACT),impact),
         ('events.csv.gz',(*PREFIX,*FLOOR),floors),('confusion.csv.gz',(*FRAME,'method',*stats.CM),hist)):
        stats.write(folder/name,fields,rows)
    files = [__file__,reveal.__file__,score.__file__,root/'movement'/f'seed_{seed}'/'run.json',
         study/'scores'/f'seed_{seed}'/'run.json',study/'dev'/'run.json',*sources]
    data = dict(seed=seed,checkpoint=a['checkpoint'],inputs={str(p):stats.digest(Path(p)) for p in files},
          outputs={p.name:stats.digest(p) for p in sorted(folder.iterdir())},windows=len(actions),
          events=len(floors),threads=torch.get_num_threads(),seconds=monotonic()-tic)
    (folder/'run.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('scored',seed,len(actions),len(floors),round(data['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v198'))
    cli.add_argument('--study',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--workspace',type=Path,default=Path('work_dirs'))
    cli.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    g.m.initialize(0)
    torch.set_num_interop_threads(1)
    for seed in opt.seeds:
        run(opt.root,opt.workspace,opt.study,seed)
