"""Single-decode causal transport with paired motion hypotheses.

v7.3/v8.2 carry one-step nonrecursive history. Two adjacent predictions
thus use three images per camera, or two for single-frame students.
The model compares a world-anchored path and an ego-relative path at their
respective origins. Only past-to-present odometry is used for extrapolation.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_semantic_transport as tr
from tools.eval import ego_motion
from tools.eval.arrival_head import MODES as TRAIN_PILLARS, INTERVENTIONS, MARGIN_MODES, Update
PILLARS = TRAIN_PILLARS + INTERVENTIONS + MARGIN_MODES

DEFAULT_METHODS = ('chain','dual','contrast')
VISIBILITY_METHODS = ('cdf','pruned')
METHODS = DEFAULT_METHODS + ('unsigned','flux','current','release') + VISIBILITY_METHODS
FIXED = ('fixed_unsigned','fixed_flux')
SUPPORTED = ('Real_v73_conditional','Real_v82_order') + tr.bench.STUDENT_VARIANTS


def forecast_inputs(pack, model):
    """Keep training-only targets out of both route fitting and calibration.

    v9.0 is retrained in the same aligned PNG cache as its teacher variants.
    Preserve older archive scopes, including direct-prior checkpoint hashes.
    """
    bench = tr.bench
    if model in bench.SCALE_STUDENTS:
        return {k:v for k,v in pack.items() if k != 'subcell_labels'}
    if model in ('Real_v90_early',) + bench.V9_TEACHER + bench.CAMERA_STUDENTS:
        return {k:v for k,v in pack.items() if k not in ('segs','layout')}
    return pack


def calibration_hash(pack, *, model=None):
    pack = forecast_inputs(pack, model)
    digest = hashlib.sha256()
    if model in tr.bench.SCALE_STUDENTS:
        if len(pack.get('scale_sha256',''))!=64:
            raise ValueError('Missing RGB feature identity')
        digest.update(pack['scale_sha256'].encode('ascii'))
    for key in ('s2e', 'K', 'prev2cur', 'lidar_d', 'segs', 'layout'):
        if key == 'layout' and key not in pack:
            continue
        if key == 'segs' and key not in pack:
            digest.update(b'no_external_semantics')
            continue
        a = pack[key].contiguous().numpy()
        digest.update(str((key, a.dtype, a.shape)).encode())
        digest.update(memoryview(a))
    return digest.hexdigest()


def check_inputs(meta, pack):
    if 'calibration' in meta and meta['calibration'] != calibration_hash(pack,model=meta.get('model')):
        raise ValueError('Calibration, depth targets or prior cache changed')


def frame_times(pack):
    from tools.eval.audit_ego_forecast import timestamps
    clock = timestamps()
    return [clock[Path(p).parent.name] for p in pack['gt_paths']]


def indices(delta, k, nx, ny, device):
    delta, prediction = ego_motion.unpack(delta)
    step = tr.fc.planar(delta)
    ids = np.arange(nx*ny,dtype=np.int32).reshape(nx,ny)
    # Static current and previous, plus previous aligned to current.
    dest = np.linalg.matrix_power(step,k) if prediction is None else prediction[k]
    maps = [tr.fc.warp(ids, mat, fill=-1) for mat in (dest,dest@step,step)]
    return torch.as_tensor(np.stack(maps,-1).reshape(-1,3),device=device)


def query(obs, table, selected=None):
    previous, now = obs[:2]
    nz, c = now.shape[2:]
    v = selected if selected is not None else torch.arange(now.numel()//c, device=now.device)
    z = v % nz
    a,b,f = table[v//nz].unbind(1)

    def read(t, i):
        return t.reshape(-1,c)[i.clamp_min(0)*nz+z]*(i>=0)[:,None]

    # A,B world-aligned pair. C,D ego-relative pair. E,F are the alternative
    # historical samples at the origins of the respective hypotheses.
    votes = [read(now,a),read(previous,b),now.reshape(-1,c)[v],
             previous.reshape(-1,c)[v],read(previous,a),read(previous,f)]
    if len(obs)==3:
        # One unnormalized auxiliary row. Both visibility controls use
        # identical projected sites and identical training samples.
        free = obs[2].reshape(-1,2)
        wa = free[a.clamp_min(0)*nz+z]*(a>=0)[:,None]
        votes.append(torch.nn.functional.pad(torch.cat((wa,free[v]),1),(0,c-4)).to(now.dtype))
    return torch.stack(votes,1)


def release_history(now, old, rate, free=None):
    """Transfer stale class mass to free only on new positive free evidence.

    An out-of-grid observation has zero mass. Neither an occlusion nor a
    disagreement between occupied labels alone establishes a vacancy.
    """
    vacancy = ((now[:,17:] if free is None else free) - old[:,17:]).clamp_min(0.)
    loss = old[:,:17]*rate[:17].sigmoid()*vacancy
    return torch.cat((old[:,:17]-loss,old[:,17:]+loss.sum(1,keepdim=True)),1)


class PathHead(nn.Module):
    def __init__(self, mode):
        super().__init__()
        if mode not in METHODS:
            raise ValueError(mode)
        self.mode = mode
        self.register_buffer('groups',torch.tensor(tr.GROUPS))
        self.routes = nn.Parameter(torch.zeros(5,{'chain':3,'current':2}.get(mode,4)))
        self.bias = nn.Parameter(torch.zeros(18))
        for key, learn in [('agreement',mode not in ('chain','dual','current')),('direction',mode=='flux')]:
            values = torch.zeros(5,2,4)
            if learn:
                self.register_parameter(key,nn.Parameter(values))
            else:
                self.register_buffer(key,values)

    def forward(self,x,k,*,pillar=None):
        aux = x[:,6,:4].float() if x.shape[1]==7 else None
        x = x[:,:6].float()
        x = x/x.sum(-1,keepdim=True).clamp_min(1e-8)
        a,b,c,d,e,f = x.unbind(1)
        w = self.routes[k].softmax(0)
        if self.mode=='current':
            vote = (a*w[0]+c*w[1])*self.bias.exp()
            return vote/vote.sum(1,keepdim=True).clamp_min(1e-10)
        if self.mode=='release':
            g,h = self.agreement[k].index_select(1,self.groups)
            b,d = release_history(a,b,g),release_history(c,d,h)
        if self.mode in VISIBILITY_METHODS:
            if aux is None:
                raise ValueError('Missing current ray visibility')
            j = VISIBILITY_METHODS.index(self.mode)
            g,h = self.agreement[k].index_select(1,self.groups)
            b = release_history(a,b,g,aux[:,j:j+1])
            d = release_history(c,d,h,aux[:,j+2:j+3])
        world = a*w[0]+b*w[1]
        local = c*w[2]
        if self.mode!='chain':
            local = local+d*w[3]
        if self.mode=='contrast':
            g,h = self.agreement[k].index_select(1,self.groups)
            supported = x.amax(-1,keepdim=True)>0
            left = supported[:,0] & supported[:,1] & supported[:,4]
            right = supported[:,3] & supported[:,5]
            world = world * (left*g*(b-e)).exp()
            local = local * (right*h*(d-f)).exp()
        elif self.mode in ('unsigned','flux'):
            # Signed change along the same path distinguishes new support from
            # stale mass. A missing observation must not count as a change.
            g,h = self.agreement[k].index_select(1,self.groups)
            s,t = self.direction[k].index_select(1,self.groups)
            def correction(current,previous,magnitude,sign):
                valid = (current.amax(-1,keepdim=True)>0) & (previous.amax(-1,keepdim=True)>0)
                change = (current-previous)*valid
                return (magnitude*change.abs()+sign*change).exp()
            world = world*correction(a,b,g,s)
            local = local*correction(c,d,h,t)
        vote = (world+local)*self.bias.exp()
        if hasattr(self,'update'):
            if pillar is None or pillar.shape!=vote.shape:
                raise ValueError('Gather the matching per-site class and height update first')
            vote = vote*pillar.exp()
        return vote/vote.sum(1,keepdim=True).clamp_min(1e-10)

    def record(self):
        data = dict(routes=self.routes.tolist(),bias=self.bias.tolist(),agreement=self.agreement.tolist())
        if self.mode=='flux':
            data['direction'] = self.direction.tolist()
        return data

    @classmethod
    def restore(cls,mode,data):
        if mode in PILLARS:
            head = cls.restore('dual',data['base'])
            active = 'pillar_time' if mode in MARGIN_MODES else mode
            if mode in INTERVENTIONS:
                active = 'pillar_space' if mode=='pillar_blank' else 'pillar_time'
            head.update = Update.restore(active,data['update'])
            if mode in ('pillar_dual_mask','pillar_bias_mask'):
                shift = torch.zeros(5,33)
                if mode=='pillar_bias_mask':
                    shift = torch.as_tensor(data['mask_shift'],dtype=torch.float32)
                if shift.shape!=(5,33) or not torch.isfinite(shift).all():
                    raise ValueError('Bad occupancy reference')
                head.register_buffer('mask_shift',4.*torch.tanh(shift/4.))
            return head
        if mode in FIXED:
            head = cls.restore(mode[6:],data['semantic'])
            head.occupancy = cls.restore('dual',data['occupancy'])
            return head
        head = cls(mode)
        with torch.no_grad():
            for key in ('routes','bias','agreement')+(('direction',) if mode=='flux' else ()):
                getattr(head,key).copy_(torch.tensor(data[key]))
        return head

    def decide(self,x,k):
        """MAP, optionally holding every binary decision of the dual head fixed."""
        score = self(x,k)
        if not hasattr(self,'occupancy'):
            return score.argmax(-1)
        free = self.occupancy(x,k).argmax(-1)==17
        return score[...,:17].argmax(-1).masked_fill(free,17)


def compose_fixed(paths,base,semantic,out):
    """Create evaluation-only controls from matched training artifacts."""
    configs = {}
    for path in paths:
        sources = [json.loads((root/(path.stem+'.json')).read_text()) for root in (base,semantic)]
        if any(sources[0][k]!=sources[1][k] for k in sources[0] if k!='routes'):
            raise ValueError('Expected matched training sets, seeds, and base weights')
        if sources[0]['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Base checkpoint mismatch')
        routes = {key:dict(occupancy=sources[0]['routes']['dual'],
                           semantic=sources[1]['routes'][key[6:]]) for key in FIXED}
        configs[path.stem] = dict(sources[0],routes=routes)
    out.mkdir(exist_ok=False,parents=True)
    for stem,meta in configs.items():
        with (out/(stem+'.json')).open('x') as f:
            json.dump(meta,f,indent=2,allow_nan=False)


@torch.no_grad()
def observations(model,pack,ids,ego='inertia',need_visibility=False):
    state = old = None
    times = frame_times(pack) if ego!='inertia' else None
    start = 0
    for j,i in enumerate(ids):
        if j==0 or pack['scenes'][i]!=pack['scenes'][ids[j-1]]:
            state = old = None
            start = j
        feat = tr.bench.frame_features(pack,i,'cuda',model.variant)
        pts = tr.bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
        prior = None
        if model.requires_prior:
            prior = tr.bench.external_input(model,pack,i,'cuda',getattr(model,'prior_probe','clean'))
        delta = pack['prev2cur'][i] if j > start else None
        pose = delta if state is not None else None
        y, dp, _, state = model.forward_frame(feat,prior,pts,state,pose)
        now = y[0].softmax(-1).half().contiguous()
        del y
        path = delta.numpy() if delta is not None else np.eye(4)
        if times is not None and j-start >= 2:
            recent = ids[j-2:j+1]
            path = ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                          np.diff([times[v] for v in recent]),ego)
        obs = (old if old is not None else torch.zeros_like(now),now)
        if need_visibility:
            from tools.eval.history_visibility import visibility
            obs += (visibility(dp,pack['s2e'][i],pack['K'][i],pts),)
        del dp
        yield j, obs, path
        old = now


def training_samples(it, anchors, ids, labels, masks, n, seed):
    rng = np.random.default_rng(seed)
    datasets = [[] for _ in range(5)]
    valid = set(anchors)
    for j,obs,delta in it:
        if j not in valid:
            continue
        for k,ds in enumerate(datasets):
            i = ids[j+k]
            gt = labels[i].numpy().ravel()
            avail = np.flatnonzero(masks[i].numpy().ravel() & (gt<18))
            sample = rng.choice(avail,n,replace=False)
            table = indices(delta,k,*obs[1].shape[:2],'cuda')
            x = query(obs,table,torch.as_tensor(sample,device='cuda'))
            y = torch.as_tensor(gt[sample],device='cuda',dtype=torch.long)
            ds.append((x,y))
    return [(torch.cat(xs),torch.cat(ys)) for xs,ys in (zip(*ds) for ds in datasets)]


def score(it,heads,ids,scenes,anchors,labels,masks,seed,writer,*,observer=None):
    from tools.eval.path_kernel import prepare, predict
    valid = set(anchors)
    totals = {}
    configs = {m:prepare(h) for m,h in heads.items()}
    for j,obs,delta in it:
        pred = {m:predict(obs,delta,cfg,first=(not j or scenes[j]!=scenes[j-1])).cpu().numpy()
                for m,cfg in configs.items()}
        if observer is not None:
            observer(seed,j,pred)
        for k in range(5 if j in valid else 1):
            i = ids[j+k]
            gt = labels[i].numpy().ravel()
            keep = masks[i].numpy().ravel() & (gt<18)
            ref = gt[keep].astype(np.int32)*18
            for name,arr in pred.items():
                cm = np.bincount(ref+arr[k].ravel()[keep],minlength=324).reshape(18,18)
                writer.writerow([seed,scenes[j],ids[j],i,name,k,*cm.ravel()])
                groups = ['all',scenes[j]] if j in valid else []
                if k==0:
                    groups.extend(['full_3d','full_3d/'+scenes[j]])
                for group in groups:
                    key = group,name,k
                    totals[key] = totals.get(key,0)+cm
    return totals


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bench = tr.bench
    pack,train,val,labels,masks = bench.load_mini(args.cache,5)
    training,ta = tr.fc.chronology(pack,train)
    scenes,va = tr.fc.chronology(pack,val)
    if set(training)&set(scenes) or (len(ta),len(va))!=(206,138):
        raise ValueError('Unexpected split')
    keys = [p.stem.rsplit('_',1) for p in args.checkpoints]
    if len({name for name,_ in keys})!=1 or len(set(s for _,s in keys))!=len(keys):
        raise ValueError('One variant with unique seeds per directory')
    pack = forecast_inputs(pack, keys[0][0])
    args.out.mkdir(parents=True,exist_ok=False)
    for path,(name,s) in zip(args.checkpoints,keys):
        bench.verify_fold(path,5)
        if name not in SUPPORTED:
            raise ValueError('Requires at most one internal history frame')
        if 'current' in args.methods and name not in bench.STUDENT_VARIANTS:
            raise ValueError('Current image control requires a single-frame student')
        trained = json.loads((path.parent/'run.json').read_text())['args']
        if Path(trained['cache']).resolve() != args.cache.resolve():
            raise ValueError('Fit the routes with the same cache used for the base model')
        seed = int(s)
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval().cuda()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        read_rays = bool(set(args.methods).intersection(VISIBILITY_METHODS))
        stream = observations(model,pack,train,args.ego,read_rays)
        samples = training_samples(stream,ta,train,labels,masks,args.samples,seed)
        heads = tr.fit(samples,seed,args.epochs,{m:PathHead(m) for m in args.methods})
        del samples
        meta = dict(model=name,seed=seed,fold=5,sha256=digest,train_scenes=sorted(set(training)),
                    calibration=calibration_hash(pack,model=name),ego=args.ego,
                    epochs=args.epochs,samples=args.samples,train_anchors=len(ta),
                    routes={m:h.record() for m,h in heads.items()})
        if args.with_fixed:
            routes = meta['routes']
            for key in FIXED:
                if key[6:] in routes:
                    routes[key] = dict(occupancy=routes['dual'],semantic=routes[key[6:]])
        with (args.out/(path.stem+'.json')).open('x') as f:
            json.dump(meta,f,indent=2,allow_nan=False)
        print('Fitted',path.stem,flush=True)
    if not args.fit_only:
        evaluate(args,pack,val,scenes,va,labels,masks)


@torch.no_grad()
def evaluate(args,pack,val,scenes,va,labels,masks,*,interventions=None):
    with gzip.GzipFile(filename=str(args.out/'counts.csv.gz'),mode='xb',mtime=0) as buf, \
            io.TextIOWrapper(buf,newline='') as text, (args.out/'metrics.csv').open('x',newline='') as f:
        raw = csv.writer(text,lineterminator='\n')
        raw.writerow(['seed','scene','anchor','target','method','step'] +
                     [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        writer = None
        for path in args.checkpoints:
            meta = json.loads((args.out/(path.stem+'.json')).read_text())
            check_inputs(meta,pack)
            if (meta['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
                    or meta['fold']!=5 or set(meta['train_scenes'])&set(scenes)):
                raise ValueError('Checkpoint mismatch or scene overlap')
            model = tr.bench.RealV7BenchModel(meta['model'],pack['depth_w'],pack['depth_b'])
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            model.cuda().eval()
            heads = {m:PathHead.restore(m,d).eval().cuda() for m,d in meta['routes'].items()}
            read_rays = bool(set(heads).intersection(VISIBILITY_METHODS))
            cms = {}
            for key, transform in (interventions or {None:None}).items():
                active = heads
                if key is not None:
                    if not model.student or len(heads)!=1 or key not in meta['interventions']:
                        raise ValueError('Need one student readout with documented interventions')
                    model.live_transform = transform
                    active = {key:next(iter(heads.values()))}
                stream = observations(model,pack,val,meta.get('ego','inertia'),read_rays)
                cms.update(score(stream,active,val,scenes,va,labels,masks,meta['seed'],raw))
            for (scene,method,k),cm in cms.items():
                n = sum(scene in ('all',scenes[j]) for j in va)
                if scene.startswith('full_3d'):
                    n = len(val) if scene=='full_3d' else scenes.count(scene.split('/')[1])
                row = dict(model=meta['model'],seed=meta['seed'],scene=scene,anchors=n,method=method,
                           seconds=.5*k,**tr.fc.metrics(cm),checkpoint_sha256=meta['sha256'])
                if writer is None:
                    writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                if scene in ('all','full_3d'):
                    print(meta['seed'],scene,method,k,*(round(row[x],3) for x in ('miou17','geo','dynamic8','ped')))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints',nargs='+',type=Path)
    ap.add_argument('--cache',type=Path,default=tr.bench.CACHE_FILE)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=2048)
    ap.add_argument('--epochs',type=int,default=8)
    ap.add_argument('--methods',nargs='+',choices=METHODS,default=DEFAULT_METHODS)
    ap.add_argument('--ego',choices=ego_motion.MODES,default='inertia')
    ap.add_argument('--with-fixed',action='store_true')
    stages = ap.add_mutually_exclusive_group()
    stages.add_argument('--fit-only',action='store_true')
    stages.add_argument('--evaluate-only',action='store_true')
    stages.add_argument('--fixed-from',type=Path,nargs=2,metavar=('DUAL','SEMANTIC'))
    args = ap.parse_args()
    if args.with_fixed and ('dual' not in args.methods or not {'unsigned','flux'} & set(args.methods)):
        ap.error('--with-fixed requires dual and unsigned or flux')
    if args.fixed_from:
        compose_fixed(args.checkpoints,*args.fixed_from,args.out)
    if args.evaluate_only or args.fixed_from:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        pack,_,val,labels,masks = tr.bench.load_mini(args.cache,5)
        scenes,va = tr.fc.chronology(pack,val)
        evaluate(args,pack,val,scenes,va,labels,masks)
    else:
        run(args)
