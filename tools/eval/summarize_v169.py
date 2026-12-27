"""Independent two-seed track/scene audit of v165 against the matched reflect baseline."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
from itertools import product
import io
import json
from pathlib import Path

import numpy as np


SCENES = ('scene-0103','scene-0553','scene-0796','scene-0916')
GATES = ('natural','fixed','budget')
CM = tuple(f'gt{i}_pred{j}' for i in range(18) for j in range(18))
GLOBAL = ('miou17','geo','dynamic8','car','ped','occupied','false_occupied','true_occupied')
PAIR = ('entered_hit','entered_occupied','vacated_occupied','vacated_hit','joint',
        'gate_auc','class_auc','mean_win')
REGIONS = ('target','entered','vacated')
BASE = 'reflect'
DIFFS = (('paired','unpaired'),('paired',BASE),('unpaired',BASE))
WEIGHTS = ('track','scene')
COVERAGE = {0:162,1:138,2:138,3:138,4:138}


def paired(r):
    return r['status']=='moving' and min(r['entered'],r['vacated'])>0 and not r.get('alias')


def fraction(r,region,gate,field):
    return r[f'{region}_{gate}_{field}']/r[region]


def pair(r,gate):
    h = fraction(r,'entered',gate,'hit')
    p = fraction(r,'entered',gate,'occupied')
    z = fraction(r,'vacated',gate,'occupied')
    w = fraction(r,'vacated',gate,'hit')
    n = 2*r['entered']*r['vacated']
    return np.asarray([h,p,z,w,h*(1-z),r['gate_wins_x2']/n,
                       r['class_wins_x2']/n,r['mean_order_x2']/2.])


def contributions(a,b):
    """Exact entered and vacated components of the change in joint rate."""
    h,p,z = np.moveaxis(np.asarray(a)[...,:3],-1,0)
    g,q,y = np.moveaxis(np.asarray(b)[...,:3],-1,0)
    return np.stack(((1-.5*(z+y))*(h-g),-.5*(h+g)*(z-y)),axis=-1)


def swap(rows,gate):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in ('scene','anchor','target_frame','step','cls'))].append(r)
    selected,values = [],[]
    for rs in groups.values():
        if len(rs)<2:
            continue
        x = np.stack([pair(r,gate) for r in rs])
        correct = x[:,4]
        free = 1-x[:,2]
        wrong = x[:,0]*(free.sum()-free)/(len(rs)-1)
        selected.extend(rs)
        values.extend(np.stack((correct,wrong,correct-wrong),axis=1))
    return selected,np.asarray(values)


def scopes(scenes):
    yield 'all',set(scenes)
    for s in scenes:
        yield s,{s}
        yield 'without:'+s,set(scenes)-{s}


def balance(rows,values,scenes=SCENES):
    """First average windows within one trajectory, never pool voxels here."""
    if not rows:
        return {}
    if len(rows)!=len(values) or not np.isfinite(values).all():
        raise ValueError('Incomplete measurements')
    by_track = defaultdict(list)
    support = Counter()
    for r,x in zip(rows,values):
        s = r['scene']
        by_track[s,r['track']].append(x)
        for field in REGIONS:
            support[s,field] += r[field]
    by_scene = defaultdict(list)
    for (s,_),xs in by_track.items():
        by_scene[s].append(np.mean(xs,axis=0))
    result = {}
    for scope,include in scopes(scenes):
        active = sorted(include.intersection(by_scene))
        if not active:
            continue
        tracks = [v for s in active for v in by_scene[s]]
        count = sum(len(z) for (s,_),z in by_track.items() if s in active)
        info = (len(active),len(tracks),count,*(sum(support[s,f] for s in active) for f in REGIONS))
        result[scope,'track'] = info,np.mean(tracks,axis=0)
        result[scope,'scene'] = info,np.mean([np.mean(by_scene[s],axis=0) for s in active],axis=0)
    return result


def global_metrics(cm):
    hits = np.diag(cm)
    per = hits/np.maximum(1,cm.sum(0)+cm.sum(1)-hits)
    tp = cm[:17,:17].sum()
    return np.array([per[:17].mean(),tp/max(1,cm.sum()-cm[17,17]),
        per[[2,3,4,5,6,7,9,10]].mean(),per[4],per[7],cm[:,:17].sum()/max(1,cm.sum()),
        cm[17,:17].sum()/max(1,cm[17].sum()),tp/max(1,cm[:17].sum())])


def compare(data,modes):
    result = dict(data)
    for key in {k[2:] for k in data}:
        sizes = {data[(m,s,*key)][0] for m,s in product(modes,(0,1))}
        if len(sizes)!=1:
            raise ValueError('Support changed between scores')
        info = sizes.pop()
        for m in modes:
            result[(m,'avg',*key)] = info,.5*(data[(m,0,*key)][1]+data[(m,1,*key)][1])
        for a,b in DIFFS:
            if {a,b}.issubset(modes):
                for s in (0,1,'avg'):
                    result[(a+'-'+b,s,*key)] = info,result[(a,s,*key)][1]-result[(b,s,*key)][1]
    return result


def read(path):
    with (gzip.open if path.name.endswith('.gz') else open)(path,'rt',newline='') as fh:
        yield from csv.DictReader(fh)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_cm(path,seed=None):
    result = {}
    for r in read(path):
        if seed is not None and (int(r['seed'])!=seed or r['method']!='fixed_flux'):
            continue
        key = (r['scene'],int(r['anchor']),int(r.get('target_frame',r.get('target'))),int(r['step']))
        gate = r.get('gate','natural')
        cm = np.array([int(r[k]) for k in CM],dtype=np.int64).reshape(18,18)
        if (key in result.get(gate,{}) or cm.min()<0 or not cm.sum()
                or int(r.get('occupied',cm[:,:17].sum()))!=cm[:,:17].sum()):
            raise ValueError('Invalid confusion matrix or duplicate')
        result.setdefault(gate,{})[key] = cm
    expected = {'natural'} if seed is not None else set(GATES)
    if set(result)!=expected:
        raise ValueError('Missing operating point')
    for frames in result.values():
        if Counter(k[-1] for k in frames)!=COVERAGE or set(k[0] for k in frames)!=set(SCENES):
            raise ValueError('Missing frames')
    return result


def read_boxes(path,frames,reference):
    result = []
    seen = set()
    for record in read(path):
        r = {k:(v if k in ('scene','track','status') else int(v)) for k,v in record.items()}
        frame = tuple(r[k] for k in ('scene','anchor','target_frame','step'))
        if (frame not in frames or (frame,r['track']) in seen or r['cls'] not in (4,7)
                or not (0<=r['entered']<=r['target'] and r['vacated']>=0)
                or (r['static'] and (not r['target'] or r['status']=='moving'))):
            raise ValueError('Inconsistent instance')
        seen.add((frame,r['track']))
        for region,gate in product(REGIONS,GATES):
            h,p = [r[f'{region}_{gate}_{field}'] for field in ('hit','occupied')]
            if not 0<=h<=p<=r[region]:
                raise ValueError('Inconsistent counts')
            if reference and (h!=r[region+'_natural_hit'] or p!=r[region+'_natural_occupied']):
                raise ValueError('Operating point changed on reference')
        scores = [r[k+'_x2'] for k in ('gate_wins','class_wins','mean_order')]
        if (paired(r) and not (0<=min(scores[:2])<=max(scores[:2])<=2*r['entered']*r['vacated']
                               and scores[2] in (0,1,2))) or (not paired(r) and scores!=[-1]*3):
            raise ValueError('Unexpected AUC support')
        result.append(r)
    return result


def marginal(rows):
    by = defaultdict(lambda:np.zeros(2+len(GATES)*2,dtype=np.int64))
    for r in rows:
        for region in REGIONS:
            if not r[region]:
                continue
            x = [1,r[region],*(r[f'{region}_{gate}_{field}'] for gate in GATES
                              for field in ('hit','occupied'))]
            for s in ('all',r['scene']):
                by[s,r['step'],r['cls'],r['status'],region] += x
    return by


def mark_aliases(boxes,overlap):
    """Keep raw marginal support. Exclude ambiguous windows only from paired statistics."""
    fields = ('scene','anchor','target_frame','step','track','cls','entered','vacated')
    def key(r):
        return tuple(r[k] for k in fields)
    aliases = {key(r) for r in overlap}
    for r in boxes:
        if key(r) in aliases:
            r['alias'] = True
            aliases.remove(key(r))
    if aliases:
        raise ValueError('Projected overlap has no matching track observation')


def verify_marginal(rows,path,mode,seed):
    expected = {}
    for r in read(path):
        if r['method']!=mode or int(r['seed'])!=seed:
            continue
        key = r['scene'],int(2*float(r['seconds'])),int(r['class']),r['attribute'],r['subset']
        if key in expected:
            raise ValueError('Duplicate source marginal')
        expected[key] = np.array([int(r[v]) for v in ('boxes','voxels','same_class','nonfree')])
    if set(expected)!=set(rows) or any(not np.array_equal(expected[k][:2],rows[k][:2]) for k in rows):
        raise ValueError('Motion audit and CPU replay use different boxes')
    diffs = np.array([rows[k][2:4]-v[2:4] for k,v in expected.items() if k[0]=='all'])
    return dict(marginals=len(rows),largest_hit_count_difference=int(abs(diffs[:,0]).max()),
                largest_occupancy_count_difference=int(abs(diffs[:,1]).max()))


def verify_cm(counts,gpu,ref,mode):
    if any(set(by)!=set(gpu) for by in counts.values()) or set(gpu)!=set(ref):
        raise ValueError('Frame identity mismatch')
    agg = defaultdict(lambda:np.zeros((18,18),dtype=np.int64))
    for key,cm in gpu.items():
        k = key[-1]
        if counts['budget'][key][:,:17].sum()!=ref[key][:,:17].sum():
            raise ValueError('Nonempty budget mismatch')
        agg['gpu',k] += cm
        for gate,frames in counts.items():
            x = frames[key]
            if not np.array_equal(x.sum(1),cm.sum(1)) or not np.array_equal(cm.sum(1),ref[key].sum(1)):
                raise ValueError('Visible support mismatch')
            if mode==BASE and not np.array_equal(x,ref[key]):
                raise ValueError('A control changed the reference confusion')
            agg[gate,k] += x
    return {str(k):float(100*(global_metrics(agg['natural',k])-global_metrics(agg['gpu',k]))[0])
            for k in COVERAGE}


def fill(table,identity,scores):
    for key,value in scores.items():
        if identity+key in table:
            raise ValueError('Duplicate result')
        table[identity+key] = value


def collect(tables,mode,seed,counts,boxes,marginals):
    for gate,frames in counts.items():
        prefix = mode,seed,gate
        for k in COVERAGE:
            for scope,selected in scopes(SCENES):
                mats = [cm for key,cm in frames.items() if key[-1]==k and key[0] in selected]
                cm = np.sum(mats,axis=0)
                tables['global'][prefix+(k*.5,scope)] = (len(mats),int(cm.sum())),global_metrics(cm)
        ix = 2+GATES.index(gate)*2
        for (s,k,c,status,region),x in marginals.items():
            tables['marginal'][prefix+(k*.5,c,s,status,region)] = tuple(x[:2]),x[ix:ix+2]/x[1]
        for k,c in product(range(1,5),(4,7)):
            key = prefix+(k*.5,c)
            eligible = [r for r in boxes if r['step']==k and r['cls']==c]
            static = [r for r in eligible if r['static']]
            values = [[fraction(r,'target',gate,f) for f in ('hit','occupied')] for r in static]
            fill(tables['static'],key,balance(static,values))
            both = [r for r in eligible if paired(r)]
            values = [pair(r,gate) for r in both]
            fill(tables['pair'],key,balance(both,values))
            multi,scores = swap(both,gate)
            fill(tables['swap'],key,balance(multi,scores))


def decompose(boxes,pairs):
    result = {}
    for a,b in DIFFS:
        for seed in (0,1):
            first,last = boxes[a,seed],boxes[b,seed]
            for k,c in product(range(1,5),(4,7)):
                ids = [j for j,r in enumerate(first) if r['step']==k and r['cls']==c and paired(r)]
                if not ids:
                    continue
                for gate in GATES:
                    key = (a+'-'+b,seed,gate,k*.5,c)
                    obs = [first[j] for j in ids]
                    x = np.stack([pair(r,gate) for r in obs])
                    y = np.stack([pair(last[j],gate) for j in ids])
                    fill(result,key,balance(obs,contributions(x,y)))
    for mode,seed,gate,t,c,s,w in list(result):
        if seed==0:
            info,x = result[mode,seed,gate,t,c,s,w]
            result[mode,'avg',gate,t,c,s,w] = info,.5*(x+result[mode,1,gate,t,c,s,w][1])
    for key,(info,x) in result.items():
        if info!=pairs[key][0] or not np.isclose(x.sum(),pairs[key][1][4],atol=1e-12,rtol=0):
            raise ValueError('Joint-rate decomposition mismatch')
    return result


def write(path,head,rows):
    def dump(f):
        w = csv.writer(f,lineterminator='\n')
        w.writerow(head)
        for r in rows:
            if len(head)!=len(r):
                raise ValueError('Column mismatch')
            w.writerow(r)
    if path.suffix=='.gz':
        with gzip.GzipFile(filename=str(path),mode='xb',mtime=0) as raw:
            with io.TextIOWrapper(raw,newline='') as f:
                dump(f)
    else:
        with path.open('x',newline='') as f:
            dump(f)


PREFIX = ('method','seed','gate','seconds')
SUPPORT = ('class','scope','weight','scenes','tracks','observations','target','entered','vacated')
HEADS = dict(
    pair=(*SUPPORT,*PAIR),static=(*SUPPORT,'target_hit','target_occupied'),
    swap=(*SUPPORT,'joint','other_track_joint','association_gap'),
    parts=(*SUPPORT,'entered_contribution','vacated_contribution'),
    marginal=('class','scope','status','region','boxes','voxels','hit','occupied'),
    **{'global':('scope','frames','voxels',*GLOBAL)})


def save(folder,name,table):
    def rows():
        for key in sorted(table,key=lambda x:tuple(map(str,x))):
            info,vals = table[key]
            yield [*key,*info,*[f'{100*v:.9f}' for v in vals]]
    cols = PREFIX+HEADS[name]
    write(folder/(name+'.csv.gz'),cols,rows())
    if name=='global':
        write(folder/'overview.csv',cols,(r for r in rows() if r[4]=='all'))
    elif name in ('pair','static','swap','parts'):
        write(folder/(name+'_2s.csv'),cols,(r for r in rows() if r[3]==2 and r[5]=='all'))


def audit(root,modes,folder):
    tables = {k:{} for k in HEADS if k!='parts'}
    reference,boxes,meta = {},{},{}
    inputs = {}
    script = Path(__file__).with_name('replay_v169.py')
    def identity(p):
        if p not in inputs:
            inputs[p] = digest(p)
        return inputs[p]
    conflict = root/'overlap.json'
    identity(conflict)
    overlap = json.loads(conflict.read_text())
    if overlap['script']!=identity(script.with_name('overlap_v169.py')) or overlap['frames']!=714:
        raise ValueError('Unverified overlap source')
    support = order = None
    for m,s in product(modes,(0,1)):
        path = root/f'{m}_{s}'
        original = root.parent/('v150' if m==BASE else 'v165')
        manifest = path/'run.json'
        info = json.loads(manifest.read_text())
        counts,instances = path/'counts.csv.gz',path/'instances.csv.gz'
        gpu_cm,gpu_motion = original/m/'counts.csv.gz',original/'motion.csv'
        source = original/m/f'Real_v96_both_{s}.json'
        raw = json.loads(source.read_text())
        for p in (manifest,source,gpu_cm,gpu_motion):
            identity(p)
        if (m!=info['mode'] or s!=info['seed'] or info['sha256']!=raw['sha256']
            or info['script']!=identity(script) or info['counts_sha256']!=identity(counts)
            or info['instances_sha256']!=identity(instances) or info['threads']!=1
            or info['collisions']!=len(overlap['rows']) or info['windows']!=raw['windows']
            or overlap['support_sha256']!=info['support_sha256']
            or info['pair_sha256']!=raw['details'].get('pair_sha256')):
            raise ValueError('Replay metadata or region uniqueness mismatch')
        cm = read_cm(counts)
        if m==BASE:
            reference[s] = cm['natural']
        bias = np.array(info['gate_bias_relative_free'])
        thresholds = np.array(info['operating_thresholds'])
        if not np.allclose(np.exp(-bias[:17]),thresholds):
            raise ValueError('Inconsistent bias thresholds')
        by = read_boxes(instances,cm['natural'],m==BASE)
        mark_aliases(by,overlap['rows'])
        keys = [tuple(r[k] for k in ('scene','track','anchor','target_frame','step','cls','status',
                                      'static',*REGIONS)) for r in by]
        if support is None:
            support,order = info['support_sha256'],keys
        if keys!=order or len(by)!=info['rows'] or support!=info['support_sha256']:
            raise ValueError('Spatial or instance support differs')
        marg = marginal(by)
        check = verify_marginal(marg,gpu_motion,m,s)
        drift = verify_cm(cm,read_cm(gpu_cm,s)['natural'],reference[s],m)
        item = dict(**check,miou17_cpu_minus_gpu_pp=drift,checks=info['checks'],rows=info['rows'],
                    thresholds=thresholds.tolist())
        if m!=BASE:
            prior = np.array(meta[f'{BASE}_{s}']['thresholds'])
            item.update(thresholds_lower=int((thresholds<prior).sum()),
                        thresholds_higher=int((thresholds>prior).sum()),
                        relative_thresholds=(thresholds/prior).tolist())
        meta[f'{m}_{s}'] = item
        boxes[m,s] = by
        collect(tables,m,s,cm,by,marg)
    for k in tables:
        tables[k] = compare(tables[k],modes)
    if 'paired' in modes:
        tables['parts'] = decompose(boxes,tables['pair'])
    folder.mkdir(parents=True,exist_ok=False)
    for k,by in tables.items():
        save(folder,k,by)
    report = dict(support_sha256=support,runs=meta,script=digest(Path(__file__)),
                  inputs={str(p):v for p,v in inputs.items()},
                  outputs={p.name:digest(p) for p in sorted(folder.iterdir())})
    (folder/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for key,(n,v) in tables['pair'].items():
        if key[1:4]==('avg','natural',2.) and key[-2:]==('all','track'):
            print(key[0],key[4],n,np.round(100*v,4))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v169'))
    cli.add_argument('--reference-only',action='store_true')
    args = cli.parse_args()
    modes = [BASE] if args.reference_only else [BASE,'paired','unpaired']
    audit(args.root,modes,args.root/('reference' if args.reference_only else 'summary'))
