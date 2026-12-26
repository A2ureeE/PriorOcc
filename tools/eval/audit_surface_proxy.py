"""Train-fold projection diagnostic. No 3D predictions or development images."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b, physical_surface as f

MODES = ('original','raise1','raise2','raise3','rigid2')


def groups(classes):
    return dict(all=classes>=0,road=classes==11,flat=(classes>=11)&(classes<=14),
                dynamic=torch.isin(classes,torch.tensor(b.city_supervision.DYNAMIC)),
                pedestrian=classes==7,car=classes==4)


def add(stats, scene, frames, lidar, teacher):
    """Compute per-setting, common-ray, and conditional same-class scores."""
    reference = frames['original'][1]
    original = groups(reference)
    lidar = lidar.flatten()[None,:].expand_as(reference)
    near = (lidar>=1)&(lidar<45)
    for mode,(dd,cl) in frames.items():
        region = groups(cl)
        # The mapped teacher is an additional agreement diagnostic only.
        z = dd*.5+1.25
        for name,mask in region.items():
            for scope,chosen in (('each',mask),('original',original[name]),
                                  ('same',mask&(cl==reference))):
                valid = chosen&(cl>=0)
                sample = chosen&near
                pair = sample & valid
                within = pair&((z-lidar).abs()<=1.)
                data = np.array([chosen.sum(),valid.sum(),(valid&(cl==reference)).sum(),
                                 (valid&(teacher==cl)).sum(),sample.sum(),pair.sum(),within.sum(),
                                 ((z-lidar).abs()*pair).sum()],dtype=float)
                for parent in ('all',scene):
                    stats[parent,name,mode,scope] += data


def pct(a,b):
    return 100*a/b if b else ''


def mapped(q):
    # Image-space labels at the 8x8 quadrant, ordered TL, BL, TR, BR.
    q = b.subcell.quadrants(q.float()).argmax(2).transpose(0,1).reshape(4,-1)
    return torch.tensor([b.city_supervision.TABLE[i] for i in range(19)])[q]


@torch.no_grad()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    pack = b.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    ids,_ = b.scene_split(pack['scenes'],5)
    teacher,_ = b.city_supervision.load(Path('work_dirs/v106_teacher.pt'),ids,pack['gt_paths'])
    totals = defaultdict(lambda:np.zeros(8))
    for i in ids:
        points = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i]) as data:
            gt = torch.from_numpy(data['semantics'])
            visible = torch.from_numpy(data['mask_camera'].astype(bool))
        frames = {}
        for mode in MODES:
            y,mask = ((gt,visible) if mode=='original' else
                      f.proxy(gt,visible,levels=int(mode[-1]),rigid=mode=='rigid2'))
            frames[mode] = b.surface.quadrant_hits(points,y,mask,b.GRID_CFG)
        add(totals,pack['scenes'][i],frames,pack['lidar_d'][i],mapped(teacher[i][1]))
    with out.open('x',newline='') as stream:
        writer = csv.writer(stream,lineterminator='\n')
        writer.writerow(('scene','group','mode','scope','n','valid_pct','unchanged_pct',
                         'teacher_agrees_pct','laser_n','pair_n','within_1m_pct','mae_paired'))
        for key,vals in sorted(totals.items()):
            n,v,unchanged,agree,l,p,hit,mae = vals
            if n:
                writer.writerow([*key,int(n),pct(v,n),pct(unchanged,n),pct(agree,n),
                                 int(l),int(p),pct(hit,l),mae/p if p else ''])
    print(out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v112_surface_proxy.csv'))
    run(parser.parse_args().out)
