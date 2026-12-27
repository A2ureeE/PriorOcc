"""Independent aggregation of out-of-fold two-frame transfer and velocity metrics."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import report_v174 as earlier
from tools.eval import summarize_v169 as stats

MODES = ('still','short','geometry','value','protect','reverse_value','reverse_protect')
TRACK = ('scene','anchor','step','track','cls','status','target','entered','vacated')
MATCHED = {'still':'still','short':'short_forward'}
ARMS = ('short','geometry','value','protect')
EXTRA = ('epe_m','with_ego_epe_m','shifted_pct','actual_m','velocity_error_mps',
         'closer_pct','farther_pct','true_mps')


def checked(folder,config):
    manifest = json.loads((folder/config).read_text())
    if (manifest['threads']!=1 or any(stats.digest(Path(p))!=sha for p,sha in manifest['inputs'].items())
        or any(stats.digest(folder/p)!=sha for p,sha in manifest['outputs'].items())):
        raise ValueError('Changed data or fit')
    return manifest


def tables(root,seed,fold):
    prior = root.parent/'v174'/'full'/f'{fold}_{seed}'
    trained = root/'fit'/f'{fold}_{seed}'
    held = root/'held'/f'{fold}_{seed}'
    metadata = checked(trained,'gates.json')
    replay = checked(held,'run.json')
    if (metadata['seed']!=seed or metadata['fold']!=fold or replay['seed']!=seed or replay['fold']!=fold
        or set(metadata['fit'])&set(replay['held']) or replay['held']!=metadata['held']
        or set(metadata['anchors'])&set(replay['anchors']) or not metadata['checks']):
        raise ValueError('Invalid fit partition')
    cm = defaultdict(dict)
    for r in stats.read(held/'counts.csv.gz'):
        key = r['scene'],int(r['anchor']),int(r['step'])
        if key[0] not in replay['held'] or key[1] not in replay['anchors'] or r['method'] in cm[key]:
            raise ValueError('Unexpected held-out result')
        cm[key][r['method']] = np.array([int(r[k]) for k in stats.CM]).reshape(18,18)
    if len(cm)!=replay['matched_frames']:
        raise ValueError('Missing confusion matrices')
    for item in cm.values():
        if set(item)!=set(MODES) or any(not np.array_equal(x.sum(1),item['still'].sum(1))
                                       for x in item.values()):
            raise ValueError('Mismatched sites')
    verified = 0
    for r in stats.read(prior/'counts.csv.gz'):
        for name,old in MATCHED.items():
            if r['method']!=old:
                continue
            key = r['scene'],int(r['anchor']),int(r['step'])
            if not np.array_equal(cm[key][name].ravel(),[int(r[k]) for k in stats.CM]):
                raise ValueError('Original fixed or two-frame control differs')
            verified += 1
    if verified!=2*len(cm):
        raise ValueError('Failed to compare every reference')
    rows = []
    for r in stats.read(held/'tracks.csv.gz'):
        q = {k:(r[k] if k in ('scene','track','status') else int(r[k])) for k in TRACK}
        if (q['scene'],q['anchor'],q['step']) not in cm:
            raise ValueError('Track outside evaluation fold')
        q.update(truth=float(r['motion_truth_m']),source=int(r['source_pillars']),
                 ego=r['ego'],speed=float(r['true_mps']))
        if q['ego'] not in ('slow','straight','turn') or q['speed']<0 or q['source']<1:
            raise ValueError('Bad source, time, or odometry')
        values = []
        for name in MODES:
            def v(k):
                return float(r[name+'_'+k])
            hit = v('hit')/(q['entered']+q['target'])
            stale = v('stale')/max(1,q['vacated'])
            if not 0<=hit<=1 or not 0<=stale<=1:
                raise ValueError('Bad region counts')
            if not 0<=v('closer')+v('farther')<=v('moved')+1.e-10:
                raise ValueError('Movement fractions inconsistent')
            values.append([100*hit,100*stale,100*hit*(1-stale),v('motion_m'),v('combined_m'),
                           100*v('moved'),q['truth'],v('velocity_error_mps'),100*v('closer'),
                           100*v('farther'),q['speed']])
        q['values'] = np.asarray(values)
        rows.append(q)
    if len(rows)!=replay['matched_tracks']:
        raise ValueError('Missing evaluation windows')
    timings = list(stats.read(held/'timing.csv'))
    fit_info = []
    for k,model in enumerate(metadata['gates'],1):
        active = [r for r in timings if int(r['step'])==k]
        details = [sum(float(r[f'{method}_{field}']) for r in active)
                    for method in ARMS for field in ('moving','mass')]
        fit_info.append((seed,fold,k*.5,len(metadata['anchors']),len(replay['anchors']),
                        model['baseline_iou'],model['admitted'],model['nonzero'],model['positive'],
                        model['guarded'],model['static_harm'],model['paired_harm'],
                        model['accepted']['value'],model['accepted']['protect'],*details))
    return cm,rows,timings,fit_info,metadata['checks']


def aggregate(cm,rows):
    scores,targets = {},{}
    for k in (1,2):
        for scope,keep in stats.scopes(earlier.SCENES):
            selected = [v for key,v in cm.items() if key[0] in keep and key[2]==k]
            for arm in MODES:
                total = sum(by[arm] for by in selected)
                scores[k*.5,scope,arm] = (len(selected),int(total.sum())),earlier.global_scores(total)
        for c,moving in product((4,7),(True,False)):
            valid = [r for r in rows if r['step']==k and r['cls']==c and bool(r['entered'])==moving]
            values = np.stack([r['values'] for r in valid])
            field = {0:'entered',1:'vacated',2:'joint'} if moving else {0:'static'}
            if c==4:
                prefix = 'moving_' if moving else 'static_'
                field.update({i:prefix+name for i,name in enumerate(EXTRA,3)})
            for (scope,weight),(info,mean) in stats.balance(valid,values,earlier.SCENES).items():
                for arm,x in zip(MODES,mean):
                    for j,label in field.items():
                        targets[k*.5,c,scope,weight,arm,label] = info,np.array([x[j]])
    return scores,targets


def slices(rows):
    """Extra car-only slices. Do not count absent combinations as zeros."""
    groups = defaultdict(list)
    for r in rows:
        if r['cls']!=4:
            continue
        moving = bool(r['entered'])
        tags = ['ego-'+r['ego']]
        if moving:
            tags.append('speed-5plus' if r['speed']>=5. else 'speed-below5')
        else:
            tags.append('attribute-'+r['status'])
        for tag in tags:
            groups[r['step']*.5,moving,tag].append(r)
    out = {}
    for (seconds,moving,tag),items in groups.items():
        truth = 'moving' if moving else 'static'
        v = np.stack([r['values'] for r in items])
        score = stats.balance(items,v,earlier.SCENES)
        fields = {0:'entered',1:'vacated',2:'joint'} if moving else {0:'static'}
        fields.update({j:name for j,name in enumerate(EXTRA,3)})
        for weight in ('track','scene'):
            info,mean = score['all',weight]
            for arm,x in zip(MODES,mean):
                for j,name in fields.items():
                    out[seconds,truth,tag,weight,arm,name] = info,np.array([x[j]])
    return out


def compare_motion(root,groups):
    count = 0
    for r in stats.read(root.parent/'v174'/'full'/'summary'/'regions.csv.gz'):
        if r['method'] not in MATCHED.values() or r['seed']=='avg':
            continue
        name = 'short' if r['method']=='short_forward' else 'still'
        key = float(r['seconds']),int(r['class']),r['scope'],r['weight'],name,r['metric']
        value = groups[int(r['seed'])][key][1][0]
        if abs(value-float(r['percent']))>1.e-6:
            raise ValueError('Motion mismatch with v174')
        count += 1
    return count


def run(root):
    out = root/'summary'
    if out.exists():
        raise FileExistsError(out)
    total,group,extra,timing,fits = {},{},{},[],[]
    direct_checks = 0
    inputs = {}
    identity = None
    for s in (0,1):
        hist,boxes = {},[]
        for fold in 'ABC':
            cms,r,values,detail,n = tables(root,s,fold)
            direct_checks += n
            if set(cms)&set(hist):
                raise ValueError('Duplicate fold')
            for subset,name in (('fit','gates.json'),('held','run.json')):
                path = root/subset/f'{fold}_{s}'/name
                inputs[str(path)] = stats.digest(path)
            hist.update(cms)
            boxes.extend(r)
            fits.extend(detail)
            timing.extend(v for v in values if int(v['step'])==1)
        if Counter(k[2] for k in hist)!={1:206,2:206}:
            raise ValueError('Missing timestamps')
        support = [tuple(r[k] for k in (*TRACK,'source','truth','ego','speed')) for r in boxes]
        if s==0:
            identity = support
        if len(set(identity))!=len(support) or support!=identity:
            raise ValueError('Inconsistent trajectories')
        total[s],group[s] = aggregate(hist,boxes)
        extra[s] = slices(boxes)
    checked_scores = compare_motion(root,group)
    out.mkdir(parents=True)
    columns = ('seed','seconds','scope','method','frames','voxels',*earlier.GLOBAL)
    fields = ('seed','seconds','class','scope','weight','method','metric','scenes','tracks',
              'observations','target','entered','vacated','value')
    stats.write(out/'metrics.csv.gz',columns,earlier.rows(total))
    stats.write(out/'overall.csv',columns,(r for r in earlier.rows(total) if r[2]=='all'))
    stats.write(out/'motion.csv.gz',fields,earlier.rows(group))
    stats.write(out/'subgroups.csv.gz',('seed','seconds','state','subset',*fields[4:]),earlier.rows(extra))
    stats.write(out/'regions.csv',fields,(r for r in earlier.rows(group) if r[0]=='avg' and r[3]=='all'))
    stats.write(out/'support.csv',('seed','fold','seconds','training_anchors','held_anchors','baseline_iou',
          'admitted','nonzero','positive','guarded','static_harm','joint_harm','train_value','train_protect',
          *(name+'_'+k for name in ARMS for k in ('moving','mass'))),fits)
    times = {}
    for name in ('prepare_ms','propose_ms','state_bytes','all_patches_ms'):
        x = np.array([float(r[name]) for r in timing])
        times[name] = dict(mean=x.mean(),median=np.median(x),p90=np.percentile(x,90),maximum=x.max())
    manifest = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
        script=stats.digest(Path(__file__)),counterfactual_checks=direct_checks,
        matched_v174_region_scores=checked_scores,track_observations=len(identity),timing=times)
    (out/'checks.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print('verified',direct_checks,'positions and',checked_scores,'motion metrics')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v182'))
    run(cli.parse_args().root)
