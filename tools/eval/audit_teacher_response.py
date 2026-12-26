"""What class information can a noisy external teacher contribute beyond foreground?

Each teacher response matrix is fitted on five training scenes and applied to
the sixth. No student weights or development examples are used.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import teacher_response as tr


def record(totals,scene,surface,q,table,coarse):
    y = tr.matrix(surface)
    def gap(obs):
        # Expected held-out class log-likelihood gain over the mobility group.
        return (tr.matrix(obs) @ (table.log2()-coarse.log2()).T)*y
    aligned = gap(q)
    shifted = gap(q.roll(q.size(3)//2,3))
    missing = tuple(i for i in range(17) if i not in tr.cs.SHARED)
    for name,ids in [('all',tuple(range(17))),('movable',tr.GROUPS[0]),('static',tr.GROUPS[1]),
                     ('no_direct',missing),*((str(k),(k,)) for k in range(17))]:
        values = np.array([x[:,ids].double().sum().item() for x in (y,aligned,shifted)])
        for key in (scene,'all'):
            totals[key,name] += values


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(pack['scenes'],5)
    city,digest = tr.cs.load(Path('work_dirs/v106_teacher.pt'),train,pack['gt_paths'])
    hist = defaultdict(int)
    targets = {}
    for i in train:
        scene = pack['scenes'][i]
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
            sem = torch.from_numpy(gt['semantics'])
            mask = torch.from_numpy(gt['mask_camera'].astype(bool))
        target,_ = b.surface.surface_targets(pts,sem,mask,b.GRID_CFG)
        targets[i] = target
        hist[scene] += tr.co_counts(target,tr.cs.distribution(city[i][0]))
    totals = defaultdict(lambda:np.zeros(3))
    assert len(hist)==6
    for scene,table in tr.excluding_scene(hist).items():
        hist5 = sum(h for key,h in hist.items() if key!=scene)
        coarse = torch.empty_like(table)
        for ids in tr.GROUPS:
            pooled = hist5[list(ids)].sum(0)+.5
            coarse[list(ids)] = (pooled/pooled.sum()).float()
        for i in train:
            if pack['scenes'][i]==scene:
                record(totals,scene,targets[i],tr.cs.distribution(city[i][0]),table,coarse)
    with out.open('x',newline='') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow(['scene','group','cells','aligned_bits','wrong_bits','gap_bits','teacher_cache_sha256'])
        for (scene,name),(n,a,wro) in sorted(totals.items()):
            if n>0:
                w.writerow([scene,name,n,a/n,wro/n,(a-wro)/n,digest])
    print(out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v117_response.csv'))
    run(p.parse_args().out)
