"""Cross-fit the RGB training recipe inside the six original training scenes.

The first six spatial and temporal fits come from independently saved v130
jobs. Never use the fold-5 development scenes or their RGB windows here.
The held pairs may overlap FlashOcc pretraining. This is a stress test.
"""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train, report_priorocc_joint as report
from tools.eval.audit_rgb_coupling import replay
from tools.eval.stream_trained_camera import ReusableFrames
from tools.eval.refit_joint_student import CameraReader, Images, raw, paths, reference_motion
from tools.eval.mini_scores import confusion,validate_step
from tools.eval.export_rgb_windows import digest


FOLDS = dict(A=('scene-0061','scene-0655'),B=('scene-0757','scene-1094'),C=('scene-1077','scene-1100'))
ARMS = ('before','locked','open')
SEEDS = (0,1)
ar = train.ar


def members(scenes,ids,fold):
    all_names = [s for pair in FOLDS.values() for s in pair]
    if (len(ids)!=len(set(ids)) or len(all_names)!=len(set(all_names))
        or {scenes[i] for i in ids}!=set(all_names)):
        raise ValueError('Expected six complete training scenes')
    fit = [i for i in ids if scenes[i] not in FOLDS[fold]]
    held = [i for i in ids if scenes[i] in FOLDS[fold]]
    return fit,held


class Subset:
    """Remove non-fitting rows AND their projected depth from the training object."""
    frame = ar.Windows.frame
    batch = ar.Windows.batch

    def __init__(self,windows,indices,frames,weights):
        allowed = frozenset(frames)
        if (not indices or len(set(indices))!=len(indices) or windows.split!='train'
                or windows.foreground is not None or set(indices)-set(windows.ids)
                or any(j not in allowed for i in indices for j in range(i-2,i+5))):
            raise ValueError('Invalid anchor or cross-partition context')
        self.split,self.foreground = 'train',None
        self.weights = weights.clone()
        self.ids = list(indices)
        self.rows = {i:windows.rows[i] for i in indices}
        self.depth = {r['token']:windows.depth[r['token']] for r in self.rows.values()}
        if len(self.depth)!=len(indices) or weights.shape!=(18,):
            raise ValueError('Missing train samples or weights')


def prepare():
    checks = json.loads(Path('experiment_reports/v131_audit.json').read_text())
    if checks['input_manifest']!=digest(ar.MANIFEST):
        raise ValueError('Archive identity')
    source = train.b.input_cache(ar.BASE,mmap=True)
    p = {k:source[k] for k in ('K','s2e','scenes','gt_paths','has_prev')}
    del source
    p['prev2cur'] = reference_motion(p)
    ids,_ = train.b.scene_split(p['scenes'],5)
    data = ar.Windows(p,'train')
    ar.geometry(p,data)
    return p,ids,data


def partition(p,ids,windows,fold):
    fit,held = members(p['scenes'],ids,fold)
    fit_scenes,ta = train.fp.tr.fc.chronology(p,fit)
    scenes,va = train.fp.tr.fc.chronology(p,held)
    a = [fit[j] for j in ta]
    if (set(fit_scenes)&set(scenes) or len(ta)+len(va)!=206
            or a!=[i for i in windows.ids if i in fit]):
        raise ValueError('Window or sequence mismatch')
    y,m = train.score_targets(p,fit)
    weights = train.b.occupied_weights(y,m,fit)
    data = Subset(windows,a,fit,weights)
    return fit,sorted(set(fit_scenes)),data,held,scenes,set(va)


def origin(fold,seed,fit,names,data):
    root = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
    info = json.loads((root/'student.json').read_text())
    meta = info['protocol']
    setup = json.loads((root/'protocol.json').read_text())
    setup.pop('argv',None)
    ckpt,route = root/'student.pth',root/'routes.json'
    weights = json.loads((root/'training.json').read_text())['weights']
    if (meta!=setup or meta['fold']!=fold or meta['seed']!=seed or meta['student']!='Real_v109_both'
            or meta['train']!=fit or meta['train_scenes']!=names or meta['train_anchors']!=data.ids
            or tuple(meta['test_scenes'])!=FOLDS[fold] or info['sha256']!=digest(ckpt)
            or meta['pretraining']['export']!=digest(ar.BACKBONE) or meta['epochs']!=6
            or meta['route_epochs']!=8 or data.weights.tolist()!=weights):
        raise ValueError('Unmatched four-scene spatial or temporal origin')
    params = json.loads(route.read_text())
    train.fp.PathHead.restore('fixed_flux',params)
    return ckpt,route,dict(routes=dict(fixed_flux=params),train_scenes=names)


def write(path,info):
    with path.open('x') as f:
        json.dump(info,f,allow_nan=False,indent=2)


def fit_one(mode,seed,origin,data,meta,path,resume):
    if resume and path.exists():
        saved = json.loads(path.with_suffix('.json').read_text())
        if saved['identity']!=meta or saved['sha256']!=digest(path):
            raise ValueError('Cannot resume mismatched model')
        return saved
    core = train.ready(mode,seed,origin,data)
    curve,state = train.fit(mode,seed,core,data,3,expected_windows=len(data.ids))
    del state
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open('xb') as f:
        torch.save(core.state_dict(),f)
    rec = dict(identity=meta,training=curve,sha256=digest(path))
    write(path.with_suffix('.json'),rec)
    return rec


@torch.inference_mode()
def score(core,p,held,scenes,anchors,files,reader,stage):
    if core.projector is not None or core.training or core.spatial.requires_prior:
        raise ValueError('Unexpected training or prior path')
    feats = Images(core.encoder,lambda views:stage.read(reader,views),{i:files[i] for i in held})
    y,m = train.score_targets(p,held)
    rows,counts = [],[]
    for j,token,pred in replay(core,dict(p,feats=feats),held,scenes,stage.labels):
        if token!=Path(p['gt_paths'][held[j]]).parent.name:
            raise ValueError('Wrong test token')
        for step in range(5 if j in anchors else 1):
            validate_step(held,scenes,j,step,anchors)
            i = held[j+step]
            rows.append([held[j],i,step])
            counts.append(confusion(y[i].numpy(),m[i].numpy(),pred[step]))
    if len(rows)!=len(held)+4*len(anchors) or feats.n!=len(held):
        raise ValueError('Incomplete replay')
    return np.asarray(rows),np.stack(counts)


def measure(matrices):
    result = {}
    for tag,steps in [('3d',[0]),('4d',[1,2,3,4]),('2s',[4])]:
        rows = []
        for k in steps:
            cm = matrices[k]
            r = train.fp.tr.fc.metrics(cm)
            iou = np.diag(cm)*100/(cm.sum(0)+cm.sum(1)-np.diag(cm)).clip(min=1)
            rows.append(dict(miou=r['miou17'],geo=r['geo'],ped=r['ped'],ped_recall=r['ped_recall'],
                             ped_precision=r['ped_precision'],car=iou[4],truck=iou[10],dynamic=r['dynamic8'],
                             no_truck=np.delete(iou[:17],10).mean()))
        result.update({key+'_'+tag:float(np.mean([x[key] for x in rows])) for key in rows[0]})
    return result


def summarize(p,root,arms=ARMS):
    output,summary = [],[]
    reference = {}
    for seed in SEEDS:
        for mode in arms:
            boxes,stats = [],[]
            for fold in FOLDS:
                name = f'{fold}_{seed}_{mode}'
                with np.load(root/(name+'.npz'),allow_pickle=False) as d:
                    rows,counts = d['index'],d['counts']
                expected = [i for i,s in enumerate(p['scenes']) if s in FOLDS[fold]]
                scene,anchors = train.fp.tr.fc.chronology(p,expected)
                grid = [[i,i+k,k] for j,i in enumerate(expected) for k in range(5 if j in anchors else 1)]
                if (rows.tolist()!=grid or counts.shape!=(len(grid),18,18)
                        or counts.min()<0 or not np.array_equal(counts.sum(-1),
                            reference.setdefault(fold,counts.sum(-1)))):
                    raise ValueError('Incompatible counts')
                boxes.append(rows)
                stats.append(counts)
            rows,counts = np.concatenate(boxes),np.concatenate(stats)
            if len(rows)!=242+206*4 or len(np.unique(rows,axis=0))!=len(rows):
                raise ValueError('Expected the complete disjoint six-scene panel')
            case = np.asarray([p['scenes'][i] for i in rows[:,0]])
            for name in ['all',*FOLDS,*sorted(set(case))]:
                take = (np.ones(len(case),dtype=bool) if name=='all'
                        else np.isin(case,FOLDS.get(name,[name])))
                mat = [counts[take & (rows[:,2]==k)].sum(0) for k in range(5)]
                output.append(dict(seed=seed,mode=mode,subset=name,**measure(mat)))
    for mode in arms:
        for subset in sorted({r['subset'] for r in output}):
            rows = [r for r in output if r['mode']==mode and r['subset']==subset]
            summary.append(dict(mode=mode,subset=subset,**{k:np.mean([x[k] for x in rows])
                for k in rows[0] if k not in ('mode','seed','subset')}))
    report.write(root/'by_seed.csv',output)
    report.write(root/'summary.csv',summary)


def run(args,*,recipe=None):
    arms = ARMS if recipe is None else tuple(recipe.ARMS)
    fit_case = fit_one if recipe is None else recipe.fit_one
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    p,ids,windows = prepare()
    root,work = args.out,args.work
    if (work.exists() or root.exists()) and not args.resume:
        raise FileExistsError('Fresh paths required')
    if args.check:
        for fold in FOLDS:
            fit,names,data,held,_,va = partition(p,ids,windows,fold)
            for s in SEEDS:
                origin(fold,s,fit,names,data)
                print(fold,s,len(data.ids),len(held),len(va),flush=True)
        return
    root.mkdir(exist_ok=args.resume,parents=True)
    sources = {Path(s).name:digest(Path(s)) for s in (__file__,train.__file__,ar.__file__,
               ar.core.__file__,train.b.__file__,ar.MANIFEST,ar.BACKBONE)}
    if recipe is not None:
        sources.update({Path(s).name:digest(Path(s)) for s in recipe.SOURCES})
    records = raw.seg.source.build_index()
    if [r['gt_path'] for r in records]!=p['gt_paths']:
        raise ValueError('Wrong input records')
    files = {i:paths(records[i]) for i in ids}
    for fold in FOLDS:
        fit,names,data,held,scenes,va = partition(p,ids,windows,fold)
        for seed in SEEDS:
            src = origin(fold,seed,fit,names,data)
            for mode in arms:
                key = f'{fold}_{seed}_{mode}'
                path = work/(key+'.pt')
                meta = dict(fold=fold,seed=seed,mode=mode,training=names,anchors=data.ids,
                            train_frames=fit,held=held,spatial=digest(src[0]),routes=digest(src[1]),
                            code=sources,teacher_during_finetune=False,weights=data.weights.tolist(),
                            initial_student='Real_v109_both',variant=train.BASE_MODEL,
                            batch=train.BATCH,samples=train.SAMPLES,torch=str(torch.__version__))
                info = fit_case(mode,seed,src,data,meta,path,args.resume)
                print('Saved',key,info['sha256'],flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    del data,windows
    with CameraReader() as reader:
        stage = ReusableFrames()
        for fold in FOLDS:
            _,held = members(p['scenes'],ids,fold)
            scenes,va = train.fp.tr.fc.chronology(p,held)
            for seed in SEEDS:
                for mode in arms:
                    key = f'{fold}_{seed}_{mode}'
                    path = work/(key+'.pt')
                    rec = json.loads(path.with_suffix('.json').read_text())
                    chk = digest(path)
                    if rec['sha256']!=chk:
                        raise ValueError('Weight mismatch')
                    outfile = root/(key+'.npz')
                    if args.resume and outfile.exists():
                        saved = json.loads((root/(key+'.json')).read_text())
                        if saved['sha256']!=chk or saved['counts']!=digest(outfile):
                            raise ValueError('Score mismatch')
                        continue
                    core = train.new_model(train.BASE_MODEL).eval()
                    core.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
                    rows,cms = score(core.cuda(),p,held,scenes,set(va),files,reader,stage)
                    with outfile.open('xb') as f:
                        np.savez_compressed(f,index=rows,counts=cms)
                    write(root/(key+'.json'),dict(rec,counts=digest(outfile)))
                    print('Scored',key,len(rows),flush=True)
                    del core
                    torch.cuda.empty_cache()
    summarize(p,root,arms)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v147'))
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v147_finetune'))
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--check',action='store_true')
    run(ap.parse_args())
