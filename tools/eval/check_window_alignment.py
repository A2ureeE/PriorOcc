"""Measure how differences between legacy window transforms affect source indices.

The two older FP32 implementations are compared to the centered reference.
No image features, occupancies or future poses participate.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import csv
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.rgb_archive import BASE,b,fp
from tools.eval.check_student_windows import reference_motion


def run(root,out):
    if out.exists():
        raise FileExistsError(out)
    p = b.input_cache(BASE,mmap=True)
    by_token = {Path(g).parent.name:i for i,g in enumerate(p['gt_paths'])}
    correct = reference_motion(p)
    times = fp.frame_times(p)
    rows = defaultdict(lambda:np.zeros(7))
    tokens = set()
    train,test = b.scene_split(p['scenes'],5)
    eligible = {ids[j] for ids in [train,test] for j in fp.tr.fc.chronology(p,ids)[1]}
    for f in sorted(root.glob('*.pt')):
        x = torch.load(f,map_location='cpu',weights_only=True,mmap=True)
        phase = f.stem.split('_')[0]
        for j,token in enumerate(x['token']):
            if token in tokens:
                raise ValueError('Duplicate')
            tokens.add(token)
            a = by_token[token]
            if a not in eligible:
                continue
            gaps = np.diff(times[a-2:a+1])
            np.testing.assert_array_equal(x['gaps'][j],gaps)
            pairs = [arr[a-1:a+1].numpy() for arr in (correct,p['prev2cur'])]
            pairs.append(x['prev2cur'][j].numpy())
            rollouts = [fp.ego_motion.extrapolate(r,gaps,'acceleration') for r in pairs]
            for k in range(5):
                tables = [fp.indices(r,k,200,200,'cpu').numpy()[:,:2] for r in rollouts]
                for i,ref,name in [(1,0,'v86_to_center'),(2,0,'loader_to_center'),(2,1,'loader_to_v86')]:
                    diffs = abs(pairs[i]-pairs[ref])
                    acc = rows[phase,k,name]
                    acc[:4] += [1,len(tables[0]),*(tables[i]!=tables[ref]).sum(0)]
                    acc[4] = max(acc[4],diffs[:,:3,3].max())
                    acc[5] = max(acc[5],diffs[:,:3,:3].max())
                    acc[6] += int(np.any(tables[i]!=tables[ref]))
    if len(tokens)!=368 or len(rows)!=30:
        raise ValueError('Missing windows')
    with out.open('x',newline='') as f:
        wr = csv.writer(f,lineterminator='\n')
        wr.writerow(['split','step','source','anchors','pixels','moved_current','moved_prev',
                     'max_abs_translation_m','max_abs_rotation','anchors_changed'])
        for key,value in sorted(rows.items()):
            wr.writerow([*key,*value[:4].astype(int),*value[4:6],int(value[6])])


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--legacy',type=Path,default=Path('work_dirs/v131_rgb'))
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v131_positions.csv'))
    args = ap.parse_args()
    run(args.legacy,args.out)
