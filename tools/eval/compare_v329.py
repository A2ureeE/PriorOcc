"""Use identical current and predicted ego coordinates for M1 and two PriorOcc arms."""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v281 as reference
from tools.eval import fit_v312 as ref, trajectory_v329 as method, compare_v307 as core

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
require,digest,engine = ref.require,ref.digest,ref.engine
FAMILIES = ('m1','raw','refit')
ARMS = ('base',*(k+'_'+v for k in FAMILIES for v in method.MODES))


def location(fold):
    if fold<0:
        return Path('experiment_reports/v277/m1clock/results.json')
    return Path('experiment_reports/v281/m1')/str(fold)/'record.json'


def files(name):
    paths = [Path(__file__),Path(ref.__file__),Path(method.__file__),Path(core.__file__),
             Path(method.base.__file__),Path(method.base.legacy.__file__),Path(method.base.ego.__file__),
             Path(reference.__file__),Path(t.space.__file__),Path(reference.view.prev.__file__),
             *(Path('experiment_reports')/f/name/'record.json' for f in ('v312','v328'))]
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(ref.ROOT/k/str(fold)/'record.json' for k in ('raw','refit'))
        paths.append(location(fold))
    return {**joint.files(name),**ref.files(),**{str(p):digest(p) for p in paths}}


def m1(net,data,k,a,b):
    path = location(k)
    info = json.loads(path.read_text())
    require(info['source']==net.signature['checkpoint'] and
            digest(path.with_name('counts.npz'))==info['counts'],'Wrong reference model')
    training = info['training']
    if k>=0:
        require(info['train']==a and info['hold']==b and info['clock']=='lidar','M1 split changed')
        heads = [training[f'base{s}']['config'] for s in range(2)]
        names = [f'base{s}-history' for s in range(2)]
        hold = b
    else:
        require(info['arm']=='m1clock' and not info['smoke'],'Altered four-scene control')
        heads = [training[str(s)]['temporal']['config'] for s in range(2)]
        names = [f'fitted{s}' for s in range(2)]
        hold = list(range(162))
    with np.load(path.with_name('counts.npz'),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['tokens'],np.asarray(data.geometry['tokens'])[hold])
        counts = f['cm'][[list(f['modes']).index(n) for n in names]]
    return [t.kernel.prepare(t.fp.PathHead.restore('fixed_flux',h).eval().cuda()) for h in heads],hold,counts


def setup(net,data,groups,name):
    result = {}
    prior = ref.files()
    expected = np.zeros((2,len(groups),5,18,18),dtype='i4')
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        control,indices,counts = m1(net,data,k,a,b)
        expected[:,indices] = counts
        updates = {}
        for key in ('refit','raw'):
            models = ref.read(key,k,a,b,net.signature['checkpoint'],prior)
            updates[key] = [t.kernel.prepare(h) for h in models]
        result[i] = ref.setup(net,a,b,k),updates,control
    return result,expected


@torch.inference_mode()
def run(net,name,args):
    root = args.out/name
    require(not root.exists(),'New experiment only')
    sources = files(name)
    data,images,gt,groups,legacy = joint.temporal.ref.dataset(name,net)
    study,expected = setup(net,data,groups,name)
    plan = old.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    stats = np.zeros((len(ARMS),2,n,2,2),'f8')
    scenes = sorted(set(data.scenes))
    events = np.zeros((len(ARMS),2,len(scenes),4,18,18,18),'i8')
    original,active = joint.Memory(),joint.Memory()
    differences = torch.zeros(len(ARMS),device='cuda',dtype=torch.long)
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        group = groups[j]
        visual,updates,control = study[group]
        pupils,heads,constant,motion = visual
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        model,clocks = legacy[group]
        prim,initial = model(*frame)
        tracks = original.observe(prim,data,step,motion,False)
        raw,cue,_ = core.observe(net,frame,visual,step.cold)
        links = active.observe(raw,data,step,motion,False)
        d,g = data.geometry['prev2cur'][j],data.geometry['gaps'][j]
        poses = method.paths(d,g)
        forecasts = {k:old.route.trajectory(v,200,200,raw.device) for k,v in poses.items()}
        base,k,e = reference.view.prev.separate(frame[0])[0],frame[1],frame[2]
        original_camera = t.space.predict(net,base,k,e)[0].float().softmax(-1).half().contiguous()
        before = states.get('m1',original_camera)
        states['m1'] = original_camera
        plain = raw.float().softmax(-1).half().contiguous()
        preds = {k:[] for k in ARMS}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            if tracks[0] is not None:
                stats[0,s,j] = [[len(h.site),h.weight.sum()] for h in tracks[0]]
            for mode in method.MODES:
                key = 'm1_'+mode
                vol = t.kernel.predict((before,original_camera),poses[mode],control[s],first=step.cold)
                preds[key].append(vol)
                differences[ARMS.index(key)] += (vol[0]!=preds['m1_original'][-1][0]).sum()
            link = links[s+1]
            for kind,now in [('raw',plain),('refit',mod.volume(raw,cue,2))]:
                saved,prev,first,second = ref.packet(now,states.get((kind,s)),cue,step,maps,link)
                states[kind,s] = saved
                clock = updates[kind][s]
                if link is None:
                    cold = t.kernel.predict((prev,now),step.pose,clock,first=step.cold)
                for mode in method.MODES:
                    arm = kind+'_'+mode
                    index = ARMS.index(arm)
                    if link is not None:
                        vol = old.route.predict(prev,now,forecasts[mode],clock,first,second)
                        stats[index,s,j] = [[len(h.site),h.weight.sum()] for h in link]
                    else:
                        vol = cold
                    preds[arm].append(vol)
                    differences[index] += (vol[0]!=preds[kind+'_original'][-1][0]).sum()
        rows = [preds[k] for k in ARMS]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(ARMS),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    require(not differences.any(),'Current volume changed despite fixed registration')
    np.testing.assert_array_equal(stats[4:],np.broadcast_to(stats[4],stats[4:].shape))
    joint.compare(cm,ARMS,name,[('refit_original','v312','refit'),('raw_original','v312','raw'),
                                ('refit_consistent','v328','consistent')])
    ref_m1 = expected[:,:n]
    test_m1 = cm[ARMS.index('m1_original')]
    np.testing.assert_array_equal(ref_m1.sum(-1),test_m1.sum(-1))
    distance = int(np.abs(ref_m1.astype('i8')-test_m1).sum()//2)
    print(name,'M1',distance,'of',ref_m1.sum(),flush=True)
    require(distance/ref_m1.sum()<1.e-5,'M1 control mismatch')
    require(sources==files(name),'Changed sources')
    joint.temporal.finish(root,data,groups,name,ARMS,cm,events,stats,args.smoke,sources,start)
    info = dict(m1_minimum=distance,changed=differences.tolist(),counts=digest(root/'counts.npz'))
    (root/'pose.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    model = x.backbone(args.source)
    for part in args.names:
        run(model,part,args)
        gc.collect()
        torch.cuda.empty_cache()
