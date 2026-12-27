"""Attribute a strong temporal baseline to class calibration and motion evidence.

No student or new readout fitting. All paired replays use the same spatial
input and frozen coefficients, two cameras times and two odometry increments.
The only prediction that uses the label tensor is the scoring program.
"""
from argparse import ArgumentParser
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import temporal_v211 as t

require = t.require
base = Path('experiment_reports/v211_temporal')
digest = t.cache.digest
CONTROLS = ('calibrated_static','fitted','no_image_history','no_bias','no_direction',
            'no_change','no_warp','opposite','semantic_bias_only','occupied_bias_only')


def variant(head,mode):
    """Freeze the trained model and separate image changes, calibration and voting."""
    if mode not in CONTROLS:
        raise ValueError('Unknown intervention')
    y = copy.deepcopy(head)
    with torch.no_grad():
        if mode in ('no_bias','occupied_bias_only'):
            y.bias.zero_()
        if mode in ('no_bias','semantic_bias_only'):
            y.occupancy.bias.zero_()
        if mode in ('no_direction','no_change'):
            y.direction.zero_()
        if mode=='no_change':
            y.agreement.zero_()
        if mode=='opposite':
            y.direction.neg_()
    return y


def calibrated(probabilities,head):
    """Apply only class offsets. Never read history, gate weights or directions."""
    class_values = probabilities[...,:17].float()*head.bias[:17].exp()
    free = (probabilities.float()*head.occupancy.bias.exp()).argmax(-1)==17
    return class_values.argmax(-1).masked_fill(free,17).byte()


def extrapolate_labels(label,pose):
    d,p = t.ego_motion.unpack(pose)
    if p is None:
        p = [np.linalg.matrix_power(t.fp.tr.fc.planar(d),k) for k in range(5)]
    return np.stack([label]+[t.fp.tr.fc.warp(label,p[k]) for k in range(1,5)])


def heads():
    report = json.loads((base/'results.json').read_text())
    require(not report['smoke'] and report['counts']==digest(base/'counts.npz')
            and report['archive']==digest(t.cache.REPORT) and report['camera_clock']=='lidar',
            'Wrong baseline')
    items = {}
    for seed in t.SEEDS:
        record = report['training'][str(seed)]
        require(record['seed']==seed and len(record['losses'])==6,'Wrong readout')
        items[seed] = t.fp.PathHead.restore('fixed_flux',record['config']).cuda().eval()
    return items,report


def interventions(raw,previous,pose,config,weights):
    probs = raw.float().softmax(-1).half().contiguous()
    cold = previous is None
    pair = (probs if cold else previous,probs)
    answers,distances = {},{}
    for s,head in weights.items():
        for name in CONTROLS:
            if name=='calibrated_static':
                labels = calibrated(probs,head).cpu().numpy()
                out = extrapolate_labels(labels,pose)
            else:
                no_history = cold or name=='no_image_history'
                motion = np.eye(4) if name=='no_warp' else pose
                out = t.kernel.predict(pair,motion,config[name,s],first=no_history).cpu().numpy()
            answers[name+str(s)] = out
        distances[s] = np.mean(answers['calibrated_static'+str(s)][0] !=
                               answers['no_image_history'+str(s)][0]).item()
        require(distances[s]<1.e-4,'Isolated class bias differs from no history at t=0')
    return probs,answers,distances


def summarize(target,results,split,order,modes):
    rows = {i:{'token':str(v)} for i,v in zip(split.ids,split.geometry['tokens'])}
    adapter = SimpleNamespace(ids=split.ids,anchors=split.anchors,scenes=split.scenes,rows=rows)
    records = t.score.summarize(target,results,adapter,order,modes)
    # v207's serialization uses static_* labels even for learned time paths.
    return {name:{k.removeprefix('static_'):v for k,v in r.items()} for name,r in records.items()}


@torch.inference_mode()
def main(args):
    if args.out.exists():
        raise FileExistsError('Use a fresh output')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model = t.cache.ref.Reference(args.source).cuda().eval()
    weights,report = heads()
    require(model.signature['checkpoint']==report['source'],'Unexpected spatial model')
    configs = {(name,s):t.kernel.prepare(variant(head,name)) for s,head in weights.items()
               for name in CONTROLS if name!='calibrated_static'}
    pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    pack = {k:pack[k] for k in ('gt_paths','scenes','has_prev')}
    dev = t.split_data('test',pack)
    labels,masks = t.train.score_targets(pack,dev.ids)
    order = list(range(3 if args.smoke else 162))
    modes = [name+str(s) for s in weights for name in CONTROLS]
    counts = np.zeros((len(modes),len(order),5,18,18),np.int32)
    previous = None
    disagreements = []
    for j in order:
        if dev.geometry['gaps'][j,1]==0.:
            previous = None
        raw = t.observation(model,dev,j)
        previous,pred,distances = interventions(raw,previous,t.get_pose(dev.geometry,j),configs,weights)
        disagreements.extend(distances.values())
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            i = dev.ids[j+k]
            gt,mask = labels[i].numpy(),masks[i].numpy()
            for n,key in enumerate(modes):
                counts[n,j,k] = t.mini_scores.confusion(gt,mask,pred[key][k])
        if j%24==0:
            print('Read',j,flush=True)
    with np.load(base/'counts.npz',allow_pickle=False) as z:
        saved = {str(k):c for k,c in zip(z['modes'],z['cm'])}
    errors = {}
    for n,name in enumerate(modes):
        if name not in saved:
            continue
        r = saved[name][order].astype(np.int64)
        np.testing.assert_array_equal(counts[n].sum(-1),r.sum(-1))
        errors[name] = float(np.abs(counts[n]-r).sum()/2/r.sum())
    require(len(errors)==4 and max(errors.values())<.0001,'Failed to match v211 results')
    args.out.mkdir(parents=True)
    metrics = summarize(args.out,counts,dev,order,modes)
    evidence = dict(baseline=digest(base/'results.json'),program=digest(Path(__file__)),
                    camera=digest(Path(t.__file__)),smoke=args.smoke,minimum_mismatch_fraction=errors,
                    counts=digest(args.out/'counts.npz'),metrics=metrics,
                    maximum_static_no_history_now_mismatch=max(disagreements))
    (args.out/'results.json').write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n')
    for name in CONTROLS:
        print(name,*[round(np.mean([metrics[name+str(s)][k] for s in t.SEEDS]),5)
                       for k in ('now','future_mean','two_seconds')])


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
