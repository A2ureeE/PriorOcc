"""Train a camera student with registered input policies on the common B4 protocol.

Each protocol supplies its own training and test window factory. The ordinary
camera reference is always retained; extra comparison arms, if present, are
loaded from closed reports, never trained into the new candidate.
"""
from argparse import ArgumentParser, Namespace
import gc
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_causal_camera as driver, run_v95

base,t,ar = driver.base,driver.train,driver.train.ar


def validate(data,pack,split,expected,arm):
    if (data.foreground is not None or data.split!=split or list(data.ids)!=list(expected)
            or data.policy!=arm):
        raise ValueError('Wrong registered arm, teacher, split or observation order')
    for i in data.ids:
        row = data.rows[i]
        if (row['token']!=Path(pack['gt_paths'][i]).parent.name
                or row['rgb'].shape!=(2,6,256,704,3) or row['rgb'].dtype!=torch.uint8
                or not row['image_valid'][0] and row['rgb'][0].any()):
            raise ValueError('Missing or unmatched observation')
        for back in range(1+int(row['image_valid'][0])):
            if not torch.equal(row['s2e'][1-back],pack['s2e'][i-back]):
                raise ValueError('Extrinsics changed')
        if split=='train':
            d = data.frame(row['token'],row['lidar_path'],row['K'][1].numpy(),row['s2e'][1].numpy())
            if d.shape!=(6,16,44) or not ((d==0)|((d>=1.)&(d<45.))).all():
                raise ValueError('Broken range targets')
        elif data.depth or set(row)!=ar.adapter.INPUT_KEYS:
            raise ValueError('Test set includes extra fields')
    return data


def compare(spec):
    folders = [driver.REFERENCE,*getattr(spec,'COMPARISONS',())]
    if len({p.name for p in folders})!=len(folders) or set(p.name for p in folders)&set(spec.ARMS):
        raise ValueError('Ambiguous run names')
    return folders


def run(args):
    tag = args.experiment
    spec,details = driver.identity(tag)
    root = Path('experiment_reports')/tag
    work = Path('work_dirs')/(tag+'_finetune')
    if root.exists() or (not args.check and work.exists() and not args.resume):
        raise FileExistsError('Refuse to overwrite a completed report or previous experiment')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    pack,origin,data,val = base.load_data()
    driver.check_reference(origin,data)
    ids = data.ids
    del data
    original = ar.Windows(pack,'test')
    ar.geometry(pack,original)
    del original
    sources = spec.verify_inputs()
    folders = compare(spec)
    details.update(registration_driver=ar.digest(Path(__file__)),inputs=sources)
    print('Verified',tag,spec.ARMS,sources,flush=True)

    def windows(split,arm):
        obj = spec.windows(pack,split,arm,sources)
        return validate(obj,pack,split,ids if split=='train' else val,arm)
    models = {}
    for arm,epochs in spec.ARMS.items():
        data = windows('train',arm)
        extra = dict(**details,**spec.identity(arm,sources))
        if not args.check:
            for seed in (0,1):
                path = work/arm/f'student_{seed}.pt'
                if not (args.resume and path.exists()):
                    model = base.student(spec,arm,seed,origin[seed],data)
                    t.save(arm,seed,origin[seed],data,epochs,path,model=model,details=extra)
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                meta = driver.checked(path,origin[seed],arm,seed,epochs,extra)
                models[arm,seed] = path,meta
                print('Saved',arm,seed,meta['sha256'],flush=True)
        del data
        if args.check:
            test = windows('test',arm)
            print('Checked',arm,len(ids),len(test.ids),flush=True)
            del test
    if args.check:
        return
    if spec.verify_inputs()!=sources:
        raise ValueError('Registered input manifest changed')
    labels,masks = t.score_targets(pack,val)
    scenes,anchors = t.fp.tr.fc.chronology(pack,val)
    motion = base.Motion(base.Strata(pack,val,labels,masks),val,scenes,anchors)
    for arm in spec.ARMS:
        test = windows('test',arm)
        with base.Writer(root/arm,pack,val) as writer:
            for seed in (0,1):
                path,meta = models[arm,seed]
                if meta['mode']!=test.policy:
                    raise ValueError('Test and training policies do not match')
                it = driver.predictions(path,meta,test)
                writer.score(meta,labels,masks,base.observed(motion,arm,seed,it))
                print('Scored',arm,seed,flush=True)
        folders.append(root/arm)
        del test
    motion.save(root/'motion.csv')
    base.report.run(folders,root/'summary',leave_one_out=True)
    base.decompose.main(Namespace(base=driver.REFERENCE/'fixed_flux',
          candidates=[p/'fixed_flux' for p in folders[1:]],seeds=(0,1),out=root/'iou.csv'))


def stages(tag):
    spec,_ = driver.identity(tag)
    root = Path('experiment_reports')/tag
    yield 'train',['train_registered.py',tag]
    yield 'sensitivity',['replicate_v120.py',*compare(spec),*(root/m for m in spec.ARMS),
                         '--counts-only','--out',root/'recomputed']


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('experiment')
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    group.add_argument('--pipeline',action='store_true')
    group.add_argument('--resume',action='store_true')
    cli.add_argument('--start',choices=('train','sensitivity'),default='train')
    cli.add_argument('--log',type=Path)
    cli.add_argument('--list',action='store_true')
    options = cli.parse_args()
    if options.pipeline or options.list:
        run_v95.run(options,stages)
    else:
        run(options)
