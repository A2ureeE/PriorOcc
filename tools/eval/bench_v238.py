"""Run the exact v230 RGB timer with either the Torch or Triton projector."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_stream_v230 as b, check_v238 as check

ref,fast,f,st = check.ref,check.fast,check.ref.f,b.st
REGISTRY = dict(inverse8='v236',plain4='v236',spread8='v236',plain1='v237',
                plain2='v237',plain8='v237',balanced8='v237')
DEFAULT = ('native.fp16','native.fast','top2.fast','all_restore.fp16','all_restore.fast',
           'plain4.fp16','plain4.fast','inverse8.fp16','inverse8.fast')


class Timed(st.CameraStream):
    def __init__(self,model,arm,precision,device='cuda'):
        if precision not in ('fast','fp16'):
            raise ValueError('Only FP16 per v230')
        super().__init__(model,arm,'fp16',device)
        self.fused = precision=='fast'
        self.prior = f.load(0).to(device) if arm in ('inverse8','spread8','balanced8') else None

    def grid(self,x,k,e):
        if self.fused:
            return fast.project(self.model,self.prior,x,k,e,self.arm)
        if self.arm in REGISTRY:
            return ref.project(self.model,self.prior,x,k,e,self.arm)
        return super().grid(x,k,e)


def run(args):
    report = args.verification/'verified.json'
    info = json.loads(report.read_text())
    b.require(info['sources']['fast_v238.py']==b.digest(Path(fast.__file__)) and
              (args.smoke or not info['smoke']) and
              b.digest(args.verification/'samples.csv')==info['sources']['samples.csv'],
              'Verify the exact projector first')
    for mode in args.modes:
        if mode.endswith('.fast'):
            b.require(mode.split('.')[0] in info['maxima'],'Check each optimized control')
    # Version-local dependency injection. The original benchmark and all
    # timer boundaries stay untouched. Restore the global registry on exit.
    with patch.dict(st.REGISTRY,REGISTRY),patch.object(st,'CameraStream',Timed):
        b.main(args)
    extra = {}
    for method in args.modes:
        arm = method.split('.')[0]
        slow,quick = arm+'.fp16',arm+'.fast'
        if slow not in args.modes or quick not in args.modes or arm in extra:
            continue
        left,right = [np.load(args.out/m/'counts.npz',allow_pickle=False) for m in (slow,quick)]
        try:
            for k in left.files:
                if k!='cm':
                    np.testing.assert_array_equal(left[k],right[k])
            a,z = left['cm'].astype(np.int64),right['cm'].astype(np.int64)
            np.testing.assert_array_equal(a.sum(-1),z.sum(-1))
            diff = float(np.abs(a-z).sum()/2/a.sum())
            b.require(diff<.001,'Large histogram change during fused replay')
            extra[arm] = dict(minimum_changed=diff)
        finally:
            left.close()
            right.close()
    sources = [Path(module.__file__) for module in (st,b,ref,fast,check)]
    sources += [Path(__file__),args.out/'summary.json',report]
    meta = dict(fp16=True,comparisons=extra,files={p.name:b.digest(p) for p in sources})
    (args.out/'implementation.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--verification',type=Path,default=Path('experiment_reports/v238_check'))
    a.add_argument('--modes',nargs='+',default=DEFAULT)
    a.add_argument('--smoke',action='store_true')
    run(a.parse_args())
