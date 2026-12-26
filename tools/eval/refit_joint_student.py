"""Re-fit and exchange causal decisions after the image encoder has moved.

Each frame is newly encoded from its six original JPEGs. Never re-use the
old RGB feature tensor. Re-use the same training samples, temporal protocol
and clock as the frozen-feature screen. No evaluation labels enter fit().
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp, fit_occupied_gate as gates
from tools.eval import report_priorocc_joint as report
from tools.eval import train_camera_mini as train
from tools.eval import stream_trained_camera as live
from tools.eval.bench_camera_ingest import paths,live as raw
from tools.eval.camera_ingest import CameraReader
from tools.eval.check_priorocc_v7_images import normalized
from tools.eval.check_student_windows import reference_motion
from tools.eval.mini_scores import Writer
from tools.eval.export_rgb_windows import digest
from tools.eval.audit_path_motion import Strata


class Motion:
    def __init__(self,strata,ids,scenes,anchors):
        self.strata,self.ids,self.scenes = strata,ids,scenes
        self.valid = set(anchors)
        self.counts = defaultdict(lambda:np.zeros(5,dtype=np.float64))

    def __call__(self,seed,j,pred):
        for k in range(5 if j in self.valid else 1):
            a,t = self.ids[j],self.ids[j+k]
            for _,c,status,region,ix in self.strata.subsets(a,t):
                for name,p in pred.items():
                    x = p[k].ravel()[ix]
                    hit,occ = (x==c).sum(),(x!=17).sum()
                    row = [1,len(x),hit,occ,hit/len(x)]
                    for scene in ('all',self.scenes[j]):
                        self.counts[seed,name,scene,k,c,status,region] += row

    def save(self,path):
        rows = []
        for (seed,name,scene,k,c,status,region),r in sorted(self.counts.items()):
            boxes,n,hit,occ,avg = r
            rows.append(dict(seed=seed,method=name,scene=scene,seconds=.5*k,**{'class':c},
                attribute=status,subset=region,boxes=int(boxes),voxels=int(n),same_class=int(hit),
                nonfree=int(occ),same_class_pct=100*hit/n,nonfree_pct=100*occ/n,
                box_avg_same_class_pct=100*avg/boxes))
        report.write(path,rows)


class Images:
    def __init__(self,encoder,reader,files):
        self.encoder = encoder
        self.reader = reader
        self.files = files
        self.n = 0

    @torch.no_grad()
    def __getitem__(self,i):
        views = self.reader(self.files[i]).to('cuda')
        self.n += 1
        if self.n%60==0:
            memory = live.host_usage()
            print('Encoded',self.n,memory,flush=True)
            if memory.get('RssAnon',0)>6800:
                raise RuntimeError('Unexpected host memory growth')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return self.encoder(normalized(views,'cuda'))


def settings(head):
    return dict(semantic=head.record(),occupancy=head.occupancy.record())


def fit(samples,head,seed):
    from tools.eval.components_v134 import ci_upper_record
    baseline = fp.tr.fit(samples,seed,8,{m:fp.PathHead(m) for m in ('current','dual','flux')})
    ii = dict(semantic=baseline['flux'].record(),occupancy=baseline['dual'].record())
    variants,logs = gates.fit(samples,seed,8,ii['semantic'])
    return dict(original=settings(head),current=baseline['current'].record(),ii=ii,
                **variants,upper=ci_upper_record(ii,variants['cc'])),logs


def score(writer,meta,obs,scenes,anchors,labels,masks,motion):
    heads = {k:fp.PathHead.restore('current' if k=='current' else 'fixed_flux',v).cuda().eval()
             for k,v in meta['decisions'].items()}
    seed = meta['seed']
    totals = fp.score(obs,heads,writer.ids,scenes,anchors,labels,masks,seed,writer.raw,observer=motion)
    for (scene,method,k),cm in totals.items():
        n = sum(scene in ('all',scenes[j]) for j in anchors)
        if scene.startswith('full_3d'):
            n = len(scenes) if scene=='full_3d' else scenes.count(scene.split('/')[1])
        row = dict(model=meta['model'],seed=seed,scene=scene,anchors=n,method=method,
                   seconds=.5*k,**fp.tr.fc.metrics(cm),checkpoint_sha256=meta['sha256'])
        if writer.metrics is None:
            writer.metrics = csv.DictWriter(writer.mfile,fieldnames=list(row),lineterminator='\n')
            writer.metrics.writeheader()
        writer.metrics.writerow(row)
    with (writer.root/(meta['model']+'_'+str(seed)+'.json')).open('x') as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    print('Scored',writer.root,seed,flush=True)


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = train.b.input_cache(train.ar.BASE,mmap=True)
    pack = {k:source[k] for k in ('K','s2e','scenes','gt_paths','has_prev')}
    del source
    pack['prev2cur'] = reference_motion(pack)
    records = raw.seg.source.build_index()
    if [r['gt_path'] for r in records]!=pack['gt_paths']:
        raise ValueError('Camera record ordering')
    files = [paths(r) for r in records]
    training,val = train.b.scene_split(pack['scenes'],5)
    fit_scenes,ta = fp.tr.fc.chronology(pack,training)
    scenes,va = fp.tr.fc.chronology(pack,val)
    if len(ta)!=206 or len(va)!=138 or set(fit_scenes)&set(scenes):
        raise ValueError('Unexpected split')
    labels,masks = train.score_targets(pack,training)
    held,visible = train.score_targets(pack,val)
    strata = Strata(pack,val,held,visible)
    args.out.mkdir(parents=True)
    folders = []
    for mode in args.modes:
        motion = Motion(strata,val,scenes,va)
        root = args.out/(mode+'_refit')
        folders.append(root)
        with CameraReader() as reader, Writer(root,pack,val) as writer:
            for seed in (0,1):
                file = args.work/mode/f'student_{seed}.pt'
                meta = json.loads(file.with_suffix('.json').read_text())
                if (meta['mode']!=mode or meta['seed']!=seed or meta['fold']!=5 or
                        set(meta['train_scenes'])!=set(fit_scenes) or
                        meta['windows']!=digest(train.ar.MANIFEST)):
                    raise ValueError('Student identity')
                core = live.load_core(file,meta).cuda()
                # Partition JPEG access too. The fitter's input table cannot
                # return an image from any of the four development scenes.
                def stream(ids):
                    images = Images(core.encoder,reader,{i:files[i] for i in ids})
                    return fp.observations(core.spatial,dict(pack,feats=images),ids,'acceleration')
                samples = fp.training_samples(stream(training),ta,training,labels,masks,2048,seed)
                decisions,logs = fit(samples,core.head,seed)
                del samples
                meta.update(decisions=decisions,refit_loss=logs,refit_samples=2048,refit_epochs=8,
                            refit_sha256=digest(Path(__file__)),gate_sha256=digest(Path(gates.__file__)))
                score(writer,meta,stream(val),scenes,va,held,visible,motion)
                del core
                torch.cuda.empty_cache()
        motion.save(root/'motion.csv')
    report.run(folders,args.out/'summary',leave_one_out=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v131_finetune'))
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v140'))
    ap.add_argument('--modes',nargs='+',choices=train.MODES,default=('open','teacher'))
    run(ap.parse_args())
