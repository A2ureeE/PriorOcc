"""Sequential mini comparisons for geometry, semantic routing or external priors.

Launch from the repository root in the existing avnl environment. Stages use
fresh paths. Resume only at a stage whose output has not yet been created.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


GROUPS = {'v95': ['Real_v95_binary', 'Real_v95_credit'],
          'v96': ['Real_v96_rows', 'Real_v96_peak', 'Real_v96_both'],
          'v97': ['Real_v97_prior', 'Real_v97_supervise', 'Real_v97_both'],
          'v98': ['Real_v98_layout', 'Real_v98_norm', 'Real_v98_combined']}


def stages(experiment='v95'):
    root = Path('experiment_reports')
    cache = Path('work_dirs') / {'v97':'mini_aligned.pt','v98':'v98_inputs.json'}.get(experiment,'v86_rgb.pt')
    weights = Path('work_dirs') / (experiment + '_geometry')
    variants = GROUPS[experiment]
    yield 'train', ['eval_real_nuscenes_v7.py','--fold',5,'--first-seed',0,'--n-seeds',2,
                    '--variants',*variants,'--cache',cache,'--save-dir',weights,
                    '--csv',root/(experiment + '_geometry_train.csv')]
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
    refs = [root/'v85_teacher_acc',root/'v86_surface',root/'v90_early']
    if experiment == 'v98':
        refs.extend([root/'v96_both',root/'v97_prior'])
    yield 'report', ['report_priorocc_joint.py',*refs,*cases,'--out',root/(experiment + '_joint'),'--leave-one-out']
    yield 'classes', ['decompose_priorocc_iou.py',refs[-1]/'fixed_flux',
                      *(x/'fixed_flux' for x in cases),'--out',root/(experiment + '_iou.csv')]
    yield 'manifest', ['check_student_manifest.py',
                       *(weights/f'{v}_{s}.pth' for v in variants for s in (0,1)),
                       '--cache',cache,'--out',root/(experiment + '_manifest.json')]
    if experiment in ('v97', 'v98'):
        for v in (['Real_v90_early', *variants] if experiment == 'v97' else variants):
            ref = v == 'Real_v90_early'
            directory = Path('work_dirs/v90_spatial') if ref else weights
            source = Path('work_dirs/v86_rgb.pt') if ref else cache
            tag = 'v97_baseline' if ref else v[5:]
            yield tag + '_ranges', ['audit_prior_ranges.py',
                                    *(directory/f'{v}_{s}.pth' for s in (0, 1)),
                                    '--cache',source,'--paths',root/v[5:],
                                    '--out',root/(tag + '_ranges.csv')]


def run(args):
    jobs = list(stages(args.experiment))
    first = [k for k,_ in jobs].index(args.start)
    if Path.cwd()!=Path(__file__).resolve().parents[2]:
        raise ValueError('Run from repository root')
    if args.list:
        for key,cmd in jobs[first:]:
            print(key,*cmd)
        return
    env = dict(os.environ,PYTHONHASHSEED='0',PYTHONPATH=str(Path.cwd()))
    log_path = args.log or Path('work_dirs') / (args.experiment + '_run.log')
    with log_path.open('x') as log:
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
    cli.add_argument('--experiment',choices=GROUPS,default='v95')
    cli.add_argument('--start',default='train')
    cli.add_argument('--log',type=Path)
    cli.add_argument('--list',action='store_true')
    run(cli.parse_args())
