"""Does an aligned teacher still help when used directly on a strong student?

This diagnostic *does* use an extra spatial teacher at inference. It is not
a deployment candidate. It reproduces the registered train-time target
exactly, using only the current RGB, and keeps past student features fixed.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v216 as camera, assignment_v214 as dist
from tools.eval import probe_v181 as hook, temporal_v211 as t, compare_v223 as cmp

require,digest = t.require,t.cache.digest
ARMS = ('cubic_bgr','paired','flat')
PROBES = dict(cubic_bgr=('clean','association','scrambled','joint'),
              paired=('clean','association'),flat=('clean',))


def student(arm,seed):
    if arm=='cubic_bgr':
        model,meta,_ = camera.restore(seed)
    else:
        path = Path('work_dirs/v218_finetune')/arm/f'student_{seed}.pt'
        meta = json.loads(path.with_suffix('.json').read_text())
        model = camera.driver.restore(path,meta)
        require(meta['details']['experiment']=='v218' and meta['mode']==arm,'Unexpected training arm')
    return model.eval(),meta['sha256']


def intervene(points,teacher):
    q,m,index,n,d,xyz = points
    _,slot,ok = dist.addresses(points,1)
    require(ok.all().item() and teacher.shape==(200,200,16,18),'Invalid teacher or camera grid')
    w = dist.weights(points)
    r = teacher.reshape(-1,18)[slot].float().softmax(-1)[:,:17]
    joint = dist.mix(q,r,w,index,n,False)
    association,_ = dist.project(joint,q,w,index,n)
    flat,_ = dist.project(dist.mix(q,r,w,index,n,True),q,w,index,n)
    shift = max(float(dist.summed(w*(x-q),index,n).abs().max()) for x in (association,flat))
    require(shift<1.e-5 and all((x.sum(1)-1.).abs().max()<1.e-5 for x in (association,flat,joint)),
            'The intervention changed the marginals')
    def size(value):
        return float((w*(value-q).abs()).sum()*.5/n)
    stats = dict(shift=shift,teacher_mass=size(association),flat_mass=size(flat),
                 total_mass=size(joint),retained=len(q),
                 pure_difference=float((w*(association-flat).abs()).sum()*.5/n))
    return dict(clean=q,association=association,scrambled=flat,joint=joint),stats,slot


def evaluate_sites(y,mask,slot,points,plans):
    """Retained-site label log loss. This routine does not choose the interventions."""
    truth = y.flatten()[slot].long()
    valid = mask.flatten()[slot]&(truth<17)
    weights = dist.weights(points)[:,0]*valid
    safe = truth.clamp_max(16)
    records = dict(visible=int(valid.sum()),observed=float(weights.sum()))
    for k,pred in plans.items():
        prob = pred.gather(1,safe[:,None]).flatten().clamp_min(1.e-20)
        records[k+'_loss'] = float((-weights*prob.log()).sum())
        records[k+'_correct'] = float((weights*(pred.argmax(1)==truth)).sum())
    return records


def forward(model,frame,arm,teacher):
    feat = model.encoder.encode(frame.rgb,return_scales=False)
    probe = hook.Sites()
    outputs = {}
    with patch.object(model.spatial,'live_transform',probe,create=True):
        def run():
            raw,dp,_,_ = model.spatial.forward_frame(feat,None,frame.points)
            return raw[0].float().softmax(-1).contiguous(),dp
        outputs['clean'],p = run()
        probe.check(frame.points,p)
        q,m,index,d,xyz = probe.original
        pts = dist.Points(q,m,index,dist.COUNT,d,xyz)
        plans,stats,slot = intervene(pts,teacher)
        for name in PROBES[arm][1:]:
            probe.output = plans[name]
            outputs[name],same = run()
            require(torch.equal(p,same),'Full depth or selected support changed')
    return outputs,pts,plans,stats,slot


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Refuse to overwrite the replay')
    torch.set_num_threads(1)
    pack,data = camera.windows()
    dev = t.split_data('test',pack)
    require(list(data.ids)==list(dev.ids) and set(data.anchors)==set(dev.anchors),'Wrong camera windows')
    gt,mask = t.train.score_targets(pack,data.ids)
    teacher = t.cache.ref.Reference(args.source).eval()
    seeds = (0,) if args.smoke else (0,1)
    order = list(range(3 if args.smoke else 162))
    methods = [arm+'_'+name+str(s) for arm in ARMS for name in PROBES[arm] for s in seeds]
    counts = np.zeros((len(methods),len(order),5,18,18),np.int32)
    weights,rows = {},[]
    for s in seeds:
        previous = {}
        models = {}
        for arm in ARMS:
            models[arm],weights[arm+str(s)] = student(arm,s)
        for j in order:
            i = data.ids[j]
            batch = camera.window(data,j)
            ins = camera.ar.adapter.prepare_inputs(batch,'cpu',training=False)
            require(dev.geometry['tokens'][j]==batch['token'][0],'Unmatched camera archives')
            external = t.observation(teacher,dev,j,clock='public')
            odom = t.get_pose(dev.geometry,j)
            steps = []
            for k in range(5 if j in dev.anchors else 1):
                t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
                ids = (mask[i+k]&(gt[i+k]<18)).flatten().nonzero().flatten().numpy()
                steps.append((camera.ar.fp.indices(odom,k,200,200,'cpu'),ids,gt[i+k].flatten().numpy()[ids]))
            for arm,model in models.items():
                scores,pts,plans,info,slot = forward(model,ins.current,arm,external)
                rec = evaluate_sites(gt[i],mask[i],slot,pts,plans)
                rows.append(dict(seed=s,arm=arm,j=j,scene=dev.scenes[j],**info,**rec))
                last = (previous[arm] if dev.geometry['gaps'][j,1] else torch.zeros_like(scores['clean']))
                for key,current in scores.items():
                    idx = methods.index(arm+'_'+key+str(s))
                    for k,(table,ids,truth) in enumerate(steps):
                        pred = camera.readout(model.head,(last,current),table,k,ids,{})['still']
                        counts[idx,j,k] = camera.counts(truth,pred)
                previous[arm] = scores['clean']
                del scores
            if j%20==0:
                print('Replay',s,j,flush=True)
        del models,previous
    args.out.mkdir(parents=True)
    metrics = cmp.summarize(args.out,counts,dev,order,methods)
    with (args.out/'sites.csv').open('w') as handle:
        log = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
        log.writeheader()
        log.writerows(rows)
    errors = {}
    for arm in ARMS:
        root = Path('experiment_reports')/('v196' if arm=='cubic_bgr' else 'v218')/arm
        from tools.eval import audit_v211
        index = dict(indices=np.array(dev.ids),anchor=np.array([j in dev.anchors for j in range(162)]),
                     scenes=np.array(dev.scenes))
        matched = audit_v211.reference(root,index)
        for s in seeds:
            name = arm+'_clean'+str(s)
            current = counts[methods.index(name)].astype(np.int64)
            np.testing.assert_array_equal(current.sum(-1),matched[s,order].sum(-1))
            errors[name] = float(np.abs(current-matched[s,order]).sum()/2/current.sum())
    require(max(errors.values())<.02,'Mismatch with original precision')
    files = [Path(__file__),Path(camera.__file__),Path(dist.__file__),Path(hook.__file__),
             args.out/'sites.csv',t.cache.REPORT]
    rec = dict(smoke=args.smoke,teacher=teacher.signature['checkpoint'],extra_teacher_at_inference=True,
               counts=digest(args.out/'counts.npz'),weights=weights,metrics=metrics,minimum_mismatch=errors,
               sources={p.name:digest(p) for p in files})
    (args.out/'results.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    for k,v in metrics.items():
        print(k,round(v['now'],4),round(v['future_mean'],4))


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
