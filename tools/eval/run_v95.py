"""Sequential mini comparison for supervision of the winner versus free margin.

Launch from the repository root in the existing avnl environment. Stages use
fresh paths. Resume only at a stage whose output has not yet been created.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def stages():
    root = Path('experiment_reports')
    cache = Path('work_dirs/v86_rgb.pt')
    weights = Path('work_dirs/v95_geometry')
    variants = ['Real_v95_binary','Real_v95_credit']
    yield 'train', ['eval_real_nuscenes_v7.py','--fold',5,'--first-seed',0,'--n-seeds',2,
                    '--variants',*variants,'--cache',cache,'--save-dir',weights,
                    '--csv',root/'v95_geometry_train.csv']
    cases = []
    for variant in variants:
        key = variant[5:]
        folder = root/key
        cases.append(folder)
        w = [weights/f'{variant}_{s}.pth' for s in (0,1)]
        yield key+'_fit', ['forecast_paths.py',*w,'--cache',cache,'--out',folder,'--methods',
                           'current','dual','flux','--with-fixed','--ego','acceleration']
        yield key+'_rgb', ['stream_priorocc.py','--checkpoint',w[0],'--routes',folder/(w[0].stem+'.json'),
                           '--cache',cache,'--method','all_paths','--out',root/(key+'_rgb')]
        yield key+'_motion', ['audit_path_motion.py',*w,'--cache',cache,'--paths',folder,
                              '--out',root/(key+'_motion')]
    yield 'report', ['report_priorocc_joint.py',root/'v85_teacher_acc',root/'v86_surface',
                     root/'v90_early',*cases,'--out',root/'v95_joint','--leave-one-out']
    yield 'classes', ['decompose_priorocc_iou.py',root/'v90_early/fixed_flux',
                      *(x/'fixed_flux' for x in cases),'--out',root/'v95_iou.csv']
    yield 'manifest', ['check_student_manifest.py',
                       *(weights/f'{v}_{s}.pth' for v in variants for s in (0,1)),
                       '--cache',cache,'--out',root/'v95_manifest.json']


def run(args):
    jobs = list(stages())
    first = [k for k,_ in jobs].index(args.start)
    if Path.cwd()!=Path(__file__).resolve().parents[2]:
        raise ValueError('Run from repository root')
    if args.list:
        for key,cmd in jobs[first:]:
            print(key,*cmd)
        return
    env = dict(os.environ,PYTHONHASHSEED='0',PYTHONPATH=str(Path.cwd()))
    with args.log.open('x') as log:
        for key,cmd in jobs[first:]:
            tick = time.monotonic()
            print(time.strftime('%Y-%m-%d %H:%M:%S'),key,'begin',flush=True)
            print('BEGIN',key,*cmd,file=log,flush=True)
            result = subprocess.run([sys.executable,'-u',str(Path('tools/eval')/cmd[0]),
                                     *map(str,cmd[1:])],env=env,stdout=log,stderr=subprocess.STDOUT)
            print('END',key,result.returncode,round(time.monotonic()-tick,3),file=log,flush=True)
            print(key,result.returncode,flush=True)
            result.check_returncode()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--start',choices=[k for k,_ in stages()],default='train')
    cli.add_argument('--log',type=Path,default=Path('work_dirs/v95_run.log'))
    cli.add_argument('--list',action='store_true')
    run(cli.parse_args())
