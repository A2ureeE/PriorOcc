"""Common score writer for raw CameraStudentCore replay and readout controls.

The predictor receives frame indices, never masks or future observations.
Save the same per-frame confusion protocol as foreground-free forecast_paths.
"""
import csv
import gzip
import io
import json
import numpy as np

from tools.eval import forecast_paths as fp


def confusion(y,visible,answer):
    if (answer.shape!=y.shape or visible.shape!=y.shape or answer.dtype!=np.uint8 or
            answer.size==0 or answer.max()>=18):
        raise ValueError('Expected aligned uint8 XYZ class IDs')
    good = visible & (y<18)
    return np.bincount(y[good].astype(np.int32)*18+answer[good],minlength=324).reshape(18,18)


def validate_step(ids,scenes,position,step,anchors):
    if position<0 or position+step>=len(ids) or not 0<=step<=4:
        raise ValueError('Out of range')
    if step and (position not in anchors or position<2 or position+4>=len(ids)
            or scenes[position-2]!=scenes[position] or scenes[position]!=scenes[position+4]):
        raise ValueError('Incomplete same-scene causal window')
    if ids[position]+step!=ids[position+step]:
        raise ValueError('Frame gap')


class Writer:
    """One complete output directory per variant. Write seeds serially."""
    def __init__(self,root,pack,ids):
        self.root,self.ids = root,list(ids)
        self.scenes,anchors = fp.tr.fc.chronology(pack,ids)
        self.tokens = [str(pack['gt_paths'][i]).replace(chr(92),'/').split('/')[-2] for i in ids]
        self.anchors = set(anchors)
        self.seeds = set()
        if len(ids)!=162 or len(anchors)!=138 or len(set(self.scenes))!=4:
            raise ValueError('Use full fold 5 for evaluation')

    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=False)
        self.mfile = (self.root/'metrics.csv').open('x',newline='')
        self.metrics = None
        counts = gzip.GzipFile(filename=str(self.root/'counts.csv.gz'),mode='xb',mtime=0)
        self.cfile = io.TextIOWrapper(counts,newline='')
        self.raw = csv.writer(self.cfile,lineterminator='\n')
        self.raw.writerow(['seed','scene','anchor','target','method','step']+
                          [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        return self

    def __exit__(self,*args):
        self.cfile.close()
        self.mfile.close()

    def score(self,meta,labels,masks,predictions,method='fixed_flux'):
        name,seed = meta['model'],meta['seed']
        if seed in self.seeds or meta['fold']!=5 or set(meta['train_scenes'])&set(self.scenes):
            raise ValueError('Unexpected seed or overlapping split')
        self.seeds.add(seed)
        cms = {}
        seen = set()
        for pos,token,pred in predictions:
            if pos in seen or token!=self.tokens[pos] or len(pred)!=5:
                raise ValueError('Misaligned, short or repeated prediction')
            seen.add(pos)
            scene = self.scenes[pos]
            for k in range(5 if pos in self.anchors else 1):
                validate_step(self.ids,self.scenes,pos,k,self.anchors)
                i = self.ids[pos+k]
                cm = confusion(labels[i].numpy(),masks[i].numpy(),pred[k])
                self.raw.writerow([seed,scene,self.ids[pos],i,method,k,*cm.ravel()])
                groups = ['all',scene] if pos in self.anchors else []
                if k==0:
                    groups.extend(['full_3d','full_3d/'+scene])
                for group in groups:
                    cms[group,k] = cms.get((group,k),0)+cm
        if len(seen)!=len(self.ids) or seen!=set(range(len(self.ids))):
            raise ValueError('Incomplete predictions')
        for (scene,k),cm in cms.items():
            count = sum(scene in ('all',self.scenes[j]) for j in self.anchors)
            if scene.startswith('full_3d'):
                count = len(self.ids) if scene=='full_3d' else self.scenes.count(scene.split('/')[1])
            row = dict(model=name,seed=seed,scene=scene,anchors=count,method=method,seconds=.5*k,
                       **fp.tr.fc.metrics(cm),checkpoint_sha256=meta['sha256'])
            if self.metrics is None:
                self.metrics = csv.DictWriter(self.mfile,fieldnames=list(row),lineterminator='\n')
                self.metrics.writeheader()
            self.metrics.writerow(row)
        with (self.root/f'{name}_{seed}.json').open('x') as f:
            json.dump(meta,f,indent=2,allow_nan=False)
        self.cfile.flush()
        self.mfile.flush()
        future = [fp.tr.fc.metrics(cms['all',k])['miou17'] for k in range(1,5)]
        current = fp.tr.fc.metrics(cms['full_3d',0])['miou17']
        print(self.root.name,seed,method,round(current,5),round(float(np.mean(future)),5),flush=True)
