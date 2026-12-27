"""Matched RGB experiments that require model-specific causal reconstruction.

The warm start and optimiser are shared with v150/reflect. All checkpoints
are closed and reloaded before scoring. Support restoring an experiment as a
whole after interruption, never an incomplete student or partial report.
"""
from argparse import ArgumentParser, Namespace
from collections import OrderedDict
import gc
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_matched_student as base
from tools.eval.export_rgb_windows import digest

train = base.train
REFERENCE = Path('experiment_reports/v150/reflect')


def identity(tag):
    spec,meta = base.setup(tag)
    if not hasattr(spec,'PROTOCOL') or not callable(getattr(spec,'restore',None)):
        raise ValueError('A causal protocol must provide reconstruction and a name')
    meta.update(dispatch=digest(Path(__file__)),protocol=spec.PROTOCOL,
                baseline=str(REFERENCE),reference_ids=[
                    digest(REFERENCE/f'{train.BASE_MODEL}_{s}.json') for s in (0,1)])
    return spec,meta


def check_reference(origin,data):
    # The existing v166 guard checks the exact same v150 training identities.
    if base.comparator('v166')!=REFERENCE:
        raise ValueError('Reference guard changed')
    base.verify_reference('v166',origin,data)


def restore(path,meta):
    tag = meta['details']['experiment']
    spec,details = identity(tag)
    if (path.name!=f"student_{meta['seed']}.pt" or path.parent.name!=meta['mode']
            or not all(meta['details'].get(k)==v for k,v in details.items())
            or meta['mode'] not in spec.ARMS or meta['sha256']!=digest(path)
            or meta['windows']!=digest(train.ar.MANIFEST) or meta['seed'] not in (0,1)
            or meta['epochs']!=spec.ARMS[meta['mode']] or meta['fold']!=5):
        raise ValueError('Cannot score mismatched student')
    model = spec.Student(meta['model'],train.ar.BACKBONE,samples=train.SAMPLES)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    spec.restore(model,meta)
    if model.projector is not None or not model.use_history:
        raise ValueError('No training projector or dropped history allowed at evaluation')
    return model.eval()


@torch.inference_mode()
def predictions(path,meta,test):
    if test.split!='test' or test.foreground is not None:
        raise ValueError('Only the designated RGB test windows may be used')
    model = restore(path,meta).cuda()
    for first in range(0,len(test.ids),train.BATCH):
        ids = test.ids[first:first+train.BATCH]
        data = test.batch(ids)
        if set(data)!=train.ar.adapter.INPUT_KEYS:
            raise ValueError('Extra evaluation inputs')
        rows = model(return_loss=False,**data)
        if len(rows)!=len(ids):
            raise ValueError('Incomplete predictions')
        for j,row in enumerate(rows):
            pred = np.concatenate((row['occ_current'][None],row['occ_future']))
            if row['sample_token']!=data['token'][j] or pred.shape!=(5,200,200,16):
                raise ValueError('Unexpected sequence order or output shape')
            yield first+j,row['sample_token'],pred


def checked(path,origin,arm,seed,epochs,details):
    meta = base.checked(path,origin,arm,seed,epochs,details)
    if (meta['training_code']!=digest(Path(train.__file__))
            or len(meta['training'])!=epochs
            or any(r['actual_samples']!=206 or r['batches']!=52 or r['epoch']!=j
                   for j,r in enumerate(meta['training'],1))):
        raise ValueError('Incomplete or incompatible curves')
    return meta


def run(args):
    tag = args.experiment
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    spec,details = identity(tag)
    root = Path('experiment_reports')/tag
    work = Path('work_dirs')/(tag+'_finetune')
    if root.exists() or (not args.check and work.exists() and not args.resume):
        raise FileExistsError('Refuse to overwrite model or report')
    pack,origin,data,val = base.load_data()
    check_reference(origin,data)
    base.attach_supervision(spec,data,pack,details)
    print('Verified',len(data.ids),'training windows',spec.ARMS,details,flush=True)
    if args.check:
        return
    models = OrderedDict()
    for mode,epochs in spec.ARMS.items():
        for seed in (0,1):
            path = work/mode/f'student_{seed}.pt'
            if not (args.resume and path.exists()):
                model = base.student(spec,mode,seed,origin[seed],data)
                train.save(mode,seed,origin[seed],data,epochs,path,model=model,details=details)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            info = checked(path,origin[seed],mode,seed,epochs,details)
            models[mode,seed] = path,info
            print('Saved',mode,seed,info['sha256'],flush=True)
    del data
    labels,masks = train.score_targets(pack,val)
    test = train.ar.Windows(pack,'test')
    train.ar.geometry(pack,test)
    scenes,anchors = train.fp.tr.fc.chronology(pack,val)
    motion = base.Motion(base.Strata(pack,val,labels,masks),val,scenes,anchors)
    folders = [REFERENCE]
    for mode in spec.ARMS:
        with base.Writer(root/mode,pack,val) as writer:
            for seed in (0,1):
                path,meta = models[mode,seed]
                it = predictions(path,meta,test)
                writer.score(meta,labels,masks,base.observed(motion,mode,seed,it))
                print('Scored',mode,seed,flush=True)
        folders.append(root/mode)
    motion.save(root/'motion.csv')
    base.report.run(folders,root/'summary',leave_one_out=True)
    base.decompose.main(Namespace(base=REFERENCE/'fixed_flux',
                   candidates=[p/'fixed_flux' for p in folders[1:]],seeds=(0,1),out=root/'iou.csv'))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('experiment')
    cli.add_argument('--resume',action='store_true')
    cli.add_argument('--check',action='store_true')
    run(cli.parse_args())
