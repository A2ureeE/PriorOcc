"""Compare camera experiments with their matching RGB baseline.

Use the same pretrained RGB encoder, prior, temporal warm start, samples,
shuffling and optimizer. Restore any non-parametric projection before scoring.
"""
from argparse import ArgumentParser
from collections import OrderedDict
import gc
from importlib import import_module
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train, report_priorocc_joint as report
from tools.eval import decompose_priorocc_iou as decompose
from tools.eval.mini_scores import Writer
from tools.eval.export_rgb_windows import digest
from tools.eval.refit_joint_student import Motion,Strata


def comparator(tag):
    return Path('experiment_reports')/('v150/reflect' if tag in ('v165','v166') else 'v131/open')


def attach_supervision(spec,data,pack,details):
    if not hasattr(spec,'attach'):
        return
    spec.attach(data,pack)
    extra = {key:getattr(data,key) for key in ('teacher_sha256','pair_sha256') if getattr(data,key,None)}
    if not extra or any(len(v)!=64 or set(v)-set('0123456789abcdef') for v in extra.values()):
        raise ValueError('Missing external supervision identity')
    details.update(extra)


def verify_reference(tag,origin,data):
    """Verify the comparison before spending any compute on new arms."""
    ref = comparator(tag)
    if ref.name!='reflect':
        return
    from tools.eval import protocol_v150
    for seed,(ckpt,route,base) in origin.items():
        meta = json.loads((ref/f'{train.BASE_MODEL}_{seed}.json').read_text())
        if (meta['mode']!='reflect' or meta['epochs']!=6 or meta['seed']!=seed
                or meta['batch']!=train.BATCH or meta['samples']!=train.SAMPLES
                or meta['train_scenes']!=base['train_scenes'] or meta['train_anchors']!=len(data.ids)
                or meta['windows']!=digest(train.ar.MANIFEST) or meta['teacher'] is not None
                or meta['backbone_origin']!=digest(train.ar.BACKBONE)
                or meta['spatial_origin']!=digest(ckpt) or meta['route_origin']!=digest(route)
                or meta['details']['files']['protocol_v150.py']!=digest(Path(protocol_v150.__file__))
                or not meta['use_history'] or meta['temporal_objective']!='independent'
                or meta['ego']!='acceleration'):
            raise ValueError('Unmatched reference student')


def load_data():
    ar = train.ar
    checks = json.loads(Path('experiment_reports/v131_audit.json').read_text())
    if checks['input_manifest']!=digest(ar.MANIFEST):
        raise ValueError('Unexpected source')
    original = train.b.input_cache(ar.BASE,mmap=True)
    tr,val = train.b.scene_split(original['scenes'],5)
    origin = {s:train.origin(s,original,tr) for s in (0,1)}
    pack = {k:original[k] for k in ('gt_paths','scenes','has_prev','K','s2e')}
    del original
    data = ar.Windows(pack,'train')
    ar.geometry(pack,data)
    if data.foreground is not None or set(data.ids)&set(val) or len(data.ids)!=206:
        raise ValueError('Expected original camera-only training windows')
    return pack,origin,data,val


def student(spec,arm,seed,source,data):
    def build(v):
        return spec.Student(v,train.ar.BACKBONE,samples=train.SAMPLES)
    model = train.ready('open',seed,source,data,build=build)
    if not model.use_history or not model.spatial.net.factorized:
        raise ValueError('Requires history and factorized conditional and vacancy outputs')
    model.configure(arm,seed)
    return model


def checked(path,origin,arm,seed,epochs,details):
    meta = json.loads(path.with_suffix('.json').read_text())
    ckpt,route,base = origin
    if (meta['model']!=train.BASE_MODEL or meta['mode']!=arm or meta['seed']!=seed or
        meta['train_scenes']!=base['train_scenes'] or meta['epochs']!=epochs or
        meta['batch']!=train.BATCH or meta['samples']!=train.SAMPLES or
        meta['teacher']!=details.get('teacher_sha256') or meta['fold']!=5 or meta['details']!=details or
        not meta['use_history'] or meta['windows']!=digest(train.ar.MANIFEST) or
        meta['backbone_origin']!=digest(train.ar.BACKBONE) or not path.with_suffix('.optimizer.pt').is_file()
        or meta['sha256']!=digest(path) or meta['spatial_origin']!=digest(ckpt)
        or meta['route_origin']!=digest(route)):
        raise ValueError('Mismatched training source')
    return meta


def setup(tag):
    if not (tag.startswith('v') and tag[1:].isdigit()):
        raise ValueError('Use a numerical camera protocol')
    spec = import_module('tools.eval.protocol_'+tag)
    if not spec.ARMS or any(not name.isidentifier() or name=='open' or epochs<1
                            for name,epochs in spec.ARMS.items()):
        raise ValueError('Expected named training schemes and a positive epoch budget')
    details = dict(experiment=tag,runner=digest(Path(__file__)),
        files={Path(s.__file__).name:digest(Path(s.__file__))
               for s in (spec,*spec.SOURCES,train,train.ar,train.ar.core,train.b)})
    return spec,details


def observed(motion,mode,seed,predictions):
    """Read annotations only on the scoring side, after the camera prediction."""
    for j,token,pred in predictions:
        motion(seed,j,{mode:pred})
        yield j,token,pred


def reference_motion_runs(out,motion,pack,ids,test,labels,masks):
    """Pair the raw batch scorer with the actual open, mute and now inputs."""
    trials = [('open','v131/open'),('mute','v143/mute'),('now','v143/now'),('winner','v143/winner')]
    paths = []
    for mode,name in trials:
        root = out.parent/name
        work = Path('work_dirs')/('v143_finetune/'+mode if mode in ('now','winner') else 'v131_finetune/open')
        case = out/'reference'/mode
        paths.append(case)
        with Writer(case,pack,ids) as w:
            for seed in (0,1):
                path = work/f'student_{seed}.pt'
                meta = json.loads((root/f'{train.BASE_MODEL}_{seed}.json').read_text())
                if (meta['mode']!=mode or meta['seed']!=seed or meta.get('use_history',True)!=(mode in ('open','winner'))
                    or meta['windows']!=digest(train.ar.MANIFEST)):
                    raise ValueError('Invalid temporal control')
                it = train.predictions(path,meta,test)
                w.score(meta,labels,masks,observed(motion,mode,seed,it))
    report.run(paths,out/'reference'/'summary',leave_one_out=True)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    spec,details = setup(args.experiment)
    root = Path('experiment_reports')/args.experiment
    work = Path('work_dirs')/(args.experiment+'_finetune')
    if root.exists() or (work.exists() and not args.resume):
        raise FileExistsError('Fresh destinations required. --resume reuses completed matching students')
    pack,origin,data,val = load_data()
    verify_reference(args.experiment,origin,data)
    attach_supervision(spec,data,pack,details)
    print('Verified',len(data.ids),'training windows',details,flush=True)
    rows = OrderedDict()
    for mode,epochs in spec.ARMS.items():
        for seed in (0,1):
            path = work/mode/f'student_{seed}.pt'
            base = (spec.restore(mode,seed,origin[seed][2]) if hasattr(spec,'restore')
                    else origin[seed])
            if not (args.resume and path.is_file()):
                model = student(spec,mode,seed,base,data)
                train.save(mode,seed,base,data,epochs,path,model=model,details=details)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            rows[mode,seed] = path,checked(path,base,mode,seed,epochs,details)
    del data
    labels,masks = train.score_targets(pack,val)
    test = train.ar.Windows(pack,'test')
    train.ar.geometry(pack,test)
    scenes,anchors = train.fp.tr.fc.chronology(pack,val)
    motion = Motion(Strata(pack,val,labels,masks),val,scenes,anchors)
    ref = comparator(args.experiment)
    folders = [ref]
    for mode in spec.ARMS:
        with Writer(root/mode,pack,val) as w:
            for seed in (0,1):
                path,meta = rows[mode,seed]
                it = train.predictions(path,meta,test)
                w.score(meta,labels,masks,observed(motion,mode,seed,it))
        folders.append(root/mode)
    report.run(folders,root/'summary',leave_one_out=True)
    from argparse import Namespace
    decompose.main(Namespace(base=ref/'fixed_flux',candidates=[p/'fixed_flux' for p in folders[1:]],
                             seeds=(0,1),out=root/'iou.csv'))
    if args.references:
        reference_motion_runs(root,motion,pack,val,test,labels,masks)
    motion.save(root/'motion.csv')


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('experiment')
    ap.add_argument('--resume',action='store_true')
    ap.add_argument('--references',action='store_true')
    run(ap.parse_args())
