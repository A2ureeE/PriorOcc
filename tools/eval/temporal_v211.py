"""One strong frozen camera/space reference and small matched history readouts.

The estimator never receives future images or poses. Only a tiny temporal
readout is fit on six scenes. A second seed resamples labels and window order.
The frozen R50-format weights are a diagnostic external comparison.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import archive_v211 as cache, space_v211 as space, train_camera_mini as train
from tools.eval import bench_priorocc_window as w, path_kernel as kernel
from tools.eval import score_v207 as score, mini_scores, ego_motion
from types import SimpleNamespace

require = cache.require
table = cache.table
fp = train.fp
SEEDS = (0,1)
MODES = ('static','transfer0','transfer1','fitted0','fitted1','no_image_history0','no_image_history1')


def split_data(name,pack):
    ids = train.b.scene_split(pack['scenes'],5)[int(name=='test')]
    scenes,anchors = fp.tr.fc.chronology(pack,ids)
    geom,fmaps = cache.load(name)
    require(len(ids)==len(fmaps) and tuple(scenes)==tuple(geom['scenes']) and len(anchors)==table.SAMPLES[name]
            and all(Path(pack['gt_paths'][i]).parent.name==geom['tokens'][j] for j,i in enumerate(ids)),
            'Labels, images or anchors changed')
    return SimpleNamespace(ids=ids,scenes=scenes,anchors=set(anchors),
                           geometry=geom,features=fmaps,name=name)


def get_pose(geom,i):
    delta,gaps = geom['prev2cur'][i],geom['gaps'][i]
    return ego_motion.extrapolate(delta,gaps,'acceleration') if gaps[0]>0 else delta[1]


def observation(model,data,i,clock='lidar',**kwargs):
    if clock not in ('lidar','public'):
        raise ValueError('Unknown calibration')
    device = model.depth.weight.device
    k,e = (torch.as_tensor(data.geometry[t][i:i+1],device=device) for t in ('K',clock))
    features = data.features[i].to(device)
    return space.predict(model,features,k,e,**kwargs)[0]


def draws(targets,masks,j,seed):
    rng = np.random.default_rng(np.random.SeedSequence([211,j,seed]))
    ids,values = [],[]
    for k in range(5):
        mask = masks[k].reshape(-1).numpy()
        gt = targets[k].reshape(-1).numpy()
        where = rng.choice(np.flatnonzero(mask&(gt<18)),size=train.SAMPLES,replace=False)
        ids.append(where)
        values.append(gt[where])
    return torch.as_tensor(np.stack(ids),dtype=torch.long),torch.as_tensor(np.stack(values),dtype=torch.long)


@torch.no_grad()
def samples(model,data,pack,smoke):
    require(data.name=='train' and len(data.anchors)==206,'Only train anchors here')
    labels,masks = train.score_targets(pack,data.ids)
    prev = None
    rows = {s:[] for s in SEEDS}
    for j,i in enumerate(data.ids):
        now = observation(model,data,j)
        if j in data.anchors:
            mini_scores.validate_step(data.ids,data.scenes,j,4,data.anchors)
            require(prev is not None and j>=2 and data.geometry['gaps'][j].min()>0,'Need two increments')
            pose = get_pose(data.geometry,j)
            maps = torch.stack([fp.indices(pose,k,200,200,'cuda').T for k in range(5)]).long()[None]
            for s in SEEDS:
                ids,target = draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,s)
                votes = w.selected_votes(now[None],prev[None],maps,ids.cuda()[None])
                rows[s].append((votes.half().cpu(),target))
            if smoke and len(rows[0])==4:
                break
        prev = now
        if j%48==0:
            print('Collect',j,flush=True)
    return rows


def fitted(rows,seed,smoke=False):
    """Identical two-branch loss; no spatial tuning, semantic teacher or development fitting."""
    require(len(rows)==(4 if smoke else 206),'Incomplete sample bank')
    x = torch.stack([r[0] for r in rows]).cuda()
    y = torch.stack([r[1] for r in rows]).cuda()
    head = fp.PathHead('flux')
    head.occupancy = fp.PathHead('dual')
    head = head.cuda()
    opt = torch.optim.AdamW(head.parameters(),lr=.025,weight_decay=1.e-4,fused=True)
    n = 1 if smoke else 6
    epochs = [train.batches(list(range(len(x))),seed,i) for i in range(n)]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,epochs)))
    losses = []
    for batches in epochs:
        total = []
        for batch in batches:
            ix = torch.tensor(batch,device='cuda')
            xb = x.index_select(0,ix).transpose(0,1).reshape(5,-1,4,18).float()
            yb = y.index_select(0,ix)
            opt.zero_grad(set_to_none=True)
            loss = w.temporal_loss(head,xb,yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total.append(float(loss.detach()))
        losses.append(float(np.mean(total)))
    config = dict(semantic=head.record(),occupancy=head.occupancy.record())
    restored = fp.PathHead.restore('fixed_flux',config).cuda().eval()
    for k,x0 in head.state_dict().items():
        torch.testing.assert_close(x0,restored.state_dict()[k],rtol=0,atol=0)
    return restored,dict(seed=seed,config=config,losses=losses)


def transferred(seed):
    file = Path('work_dirs/v150_finetune/reflect')/f'student_{seed}.pt'
    meta = json.loads(file.with_suffix('.json').read_text())
    require(meta['sha256']==cache.digest(file) and meta['seed']==seed and meta['mode']=='reflect',
            'Wrong student head')
    state = torch.load(file,map_location='cpu',weights_only=True)
    head = fp.PathHead('flux')
    head.occupancy = fp.PathHead('dual')
    head.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')},strict=True)
    return head.cuda().eval(),meta['sha256']


def static_labels(now,pose):
    a = now.argmax(-1).byte().cpu().numpy()
    d,p = ego_motion.unpack(pose)
    if p is None:
        p = [np.linalg.matrix_power(fp.tr.fc.planar(d),k) for k in range(5)]
    return np.stack([a]+[fp.tr.fc.warp(a,p[k]) for k in range(1,5)])


@torch.inference_mode()
def evaluate(out,model,data,pack,heads,smoke):
    require(data.name=='test' and len(data.anchors)==138,'Scoring on chronological development only')
    labels,masks = train.score_targets(pack,data.ids)
    order = list(range(3 if smoke else len(data.ids)))
    tally = np.zeros((len(MODES),len(order),5,18,18),dtype=np.int32)
    configs = {key:kernel.prepare(v) for key,v in heads.items()}
    prev = None
    for j in order:
        cold = not bool(data.geometry['gaps'][j,1])
        require(cold==(j==0 or data.scenes[j]!=data.scenes[j-1]),'Wrong reset')
        raw = observation(model,data,j)
        now = raw.softmax(-1).half().contiguous()
        pose = get_pose(data.geometry,j)
        pair = (now if cold else prev,now)
        result = dict(static=static_labels(raw,pose))
        for key,cfg in configs.items():
            result[key] = kernel.predict(pair,pose,cfg,first=cold).cpu().numpy()
            if key.startswith('fitted'):
                result['no_image_history'+key[-1]] = kernel.predict((now,now),pose,cfg,first=True).cpu().numpy()
        require(set(result)==set(MODES),'Missing control')
        prev = now
        for k in range(5 if j in data.anchors else 1):
            mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
            i = data.ids[j+k]
            gt,mask = labels[i].numpy(),masks[i].numpy()
            for n,key in enumerate(MODES):
                tally[n,j,k] = mini_scores.confusion(gt,mask,result[key][k])
        if j%32==0:
            print('Evaluation',j,flush=True)
    if smoke:
        require(sum(j in data.anchors for j in order)==1,'Unexpected smoke fixture')
    records = {i:{'token':str(t)} for i,t in zip(data.ids,data.geometry['tokens'])}
    return score.summarize(out,tally,SimpleNamespace(ids=data.ids,anchors=data.anchors,
                         scenes=data.scenes,rows=records),order,MODES)


def main(args):
    if args.out.exists():
        raise FileExistsError('Refuse to overwrite results')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model = cache.ref.Reference(args.source).cuda().eval()
    pack = train.b.input_cache(train.ar.BASE,mmap=True)
    pack = {k:pack[k] for k in ('gt_paths','scenes','has_prev')}
    tr = split_data('train',pack)
    bank = samples(model,tr,pack,args.smoke)
    heads,training,origins = {},{},{}
    for s in SEEDS:
        heads['transfer'+str(s)],origins[s] = transferred(s)
        heads['fitted'+str(s)],training[s] = fitted(bank.pop(s),s,args.smoke)
        print('Fit',s,training[s]['losses'],flush=True)
    del bank,tr
    args.out.mkdir(parents=True)
    dev = split_data('test',pack)
    results = evaluate(args.out,model,dev,pack,heads,args.smoke)
    info = dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),smoke=args.smoke,
                archive=cache.digest(cache.REPORT),source=model.signature['checkpoint'],
                camera_clock='lidar',train_anchors=4 if args.smoke else 206,
                program={Path(p).name:cache.digest(Path(p)) for p in (
                    __file__,cache.__file__,space.__file__,w.__file__,score.__file__,
                    fp.__file__,kernel.__file__,ego_motion.__file__)},
                teacher=None,results=results,transfer=origins,training=training,
                counts=cache.digest(args.out/'counts.npz'))
    (args.out/'results.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(results)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
