"""Match v150 with a controlled camera raster or a channel permutation."""
from argparse import ArgumentParser, Namespace
import gc
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as c, train_causal_camera as driver

base,t,ar = driver.base,driver.train,c.ar
ROOT = Path('experiment_reports/v196')
WORK = Path('work_dirs/v196_finetune')


def verify_files():
    meta = c.read_meta()
    for name in ('train','test'):
        for key,digest in meta[name]['hashes'].items():
            path = c.CACHE/(name+'_'+key+'.npy')
            c.ensure(ar.digest(path)==digest,'Input changed after calibration')
    return ar.digest(c.CACHE/'inputs.json')


def check_inputs(dataset,pack,split,arm,signature):
    c.ensure(dataset.policy==arm and dataset.input_sha==signature and dataset.split==split
             and dataset.foreground is None,'Incorrect camera data')
    for i in dataset.ids:
        obs = dataset.rows[i]
        warm = bool(obs['image_valid'][0])
        for step in range(1+int(warm)):
            ref = c.intrinsic(pack['K'][i-step].numpy(),dataset.grid)
            c.ensure(torch.equal(obs['K'][1-step],torch.from_numpy(ref))
                     and torch.equal(obs['s2e'][1-step],pack['s2e'][i-step]),'Ray mismatch')
        c.ensure(obs['rgb'].shape==(2,6,256,704,3) and obs['rgb'].dtype==torch.uint8
                 and (warm or not obs['rgb'][0].any()),'Broken observation')
        if split=='train':
            d = dataset.frame(obs['token'],obs['lidar_path'],obs['K'][1].numpy(),obs['s2e'][1].numpy())
            c.ensure(d.shape==(6,16,44) and ((d==0)|((d>=1.)&(d<45.))).all(),'Invalid depth targets')
        else:
            c.ensure(not dataset.depth and set(obs)==ar.adapter.INPUT_KEYS,'Forbidden evaluation source')
    first = dataset.ids[:4]
    views = dataset.batch(first)['rgb']
    target = torch.stack([dataset.rows[k]['rgb'] for k in first])
    if c.POLICIES[arm][1]:
        target = target.index_select(-1,torch.tensor([2,1,0]))
    c.ensure(torch.equal(views,target),'Wrong channel order')


def main(args):
    if ROOT.exists() or (not args.check and WORK.exists() and not args.resume):
        raise FileExistsError('Use fresh reports or explicitly resume the same incomplete training')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    spec,details = driver.identity('v196')
    pack,origin,legacy,val = base.load_data()
    driver.check_reference(origin,legacy)
    train_ids = legacy.ids
    del legacy
    original_test = ar.Windows(pack,'test')
    ar.geometry(pack,original_test)
    del original_test
    signature = verify_files()
    details['raster_driver'] = ar.digest(Path(__file__))
    print('Validated input identities',signature,'arms',spec.ARMS,flush=True)
    models = {}
    for arm,epochs in spec.ARMS.items():
        extra = {**details,**spec.identity(arm,signature)}
        data = c.Windows(pack,'train',arm,verify=False)
        check_inputs(data,pack,'train',arm,signature)
        c.ensure(train_ids==data.ids,'Training order changed')
        if not args.check:
            for seed in (0,1):
                path = WORK/arm/f'student_{seed}.pt'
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
            test = c.Windows(pack,'test',arm,verify=False)
            check_inputs(test,pack,'test',arm,signature)
            c.ensure(test.ids==list(val),'Evaluation order changed')
            print('Checked',arm,extra['channels'],len(train_ids),len(test.ids),flush=True)
            del test
    if args.check:
        return
    c.ensure(verify_files()==signature,'Changed data after training')
    labels,masks = t.score_targets(pack,val)
    scenes,anchors = t.fp.tr.fc.chronology(pack,val)
    motion = base.Motion(base.Strata(pack,val,labels,masks),val,scenes,anchors)
    folders = [driver.REFERENCE]
    for arm in spec.ARMS:
        test = c.Windows(pack,'test',arm,verify=False)
        check_inputs(test,pack,'test',arm,signature)
        c.ensure(test.ids==list(val),'Evaluation order changed')
        with base.Writer(ROOT/arm,pack,val) as writer:
            for seed in (0,1):
                path,meta = models[arm,seed]
                c.ensure(meta['mode']==test.policy,'Wrong raster at evaluation')
                it = driver.predictions(path,meta,test)
                writer.score(meta,labels,masks,base.observed(motion,arm,seed,it))
                print('Scored',arm,seed,flush=True)
        folders.append(ROOT/arm)
        del test
    motion.save(ROOT/'motion.csv')
    base.report.run(folders,ROOT/'summary',leave_one_out=True)
    base.decompose.main(Namespace(base=driver.REFERENCE/'fixed_flux',
                        candidates=[p/'fixed_flux' for p in folders[1:]],seeds=(0,1),out=ROOT/'iou.csv'))


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--resume',action='store_true')
    main(cli.parse_args())
