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
          'v98': ['Real_v98_layout', 'Real_v98_norm', 'Real_v98_combined'],
          'v100': ['Real_v100_surface','Real_v100_prior','Real_v100_repair'],
          'v101': ['Real_v101_surface','Real_v101_pooled','Real_v101_assign'],
          'v105': ['Real_v105_product','Real_v105_paired','Real_v105_support'],
          'v109': ['Real_v109_'+tag for tag in ('guard','balance','both','shift')],
          'v110': ['Real_v110_'+tag for tag in ('uniform','aligned','other')],
          'v111': ['Real_v111_'+tag for tag in ('shared','range','height','joint')],
          'v112': ['Real_v112_'+tag for tag in ('plain','surface','mass','both','global')],
          'v113': ['Real_v113_'+tag for tag in ('map','mean','other','rank')],
          'v115': ['Real_v115_'+tag for tag in ('group','transport','rotated','label','simple')],
          'v117': ['Real_v117_'+tag for tag in ('joint','within','wrong','expected')],
          'v106': ['Real_v106_'+tag for tag in
                   ('plain','binary','prob','edge','full','masked','shared')]}


def report_path(experiment):
    """Never write the aggregate report into a model directory named joint."""
    tag = experiment+'_joint'
    if 'Real_'+tag in GROUPS.get(experiment,()):
        tag = experiment+'_summary'
    return Path('experiment_reports')/tag


def stages(experiment='v95'):
    root = Path('experiment_reports')
    cache = Path('work_dirs') / {'v97':'mini_aligned.pt','v98':'v98_inputs.json',
                                 'v100':'mini_aligned.pt','v101':'v101_inputs.json'}.get(experiment,'v86_rgb.pt')
    replay = Path('work_dirs/v101_rgb.json') if experiment=='v101' else cache
    weights = Path('work_dirs') / (experiment + '_geometry')
    variants = GROUPS[experiment]
    yield 'train', ['eval_real_nuscenes_v7.py','--fold',5,'--first-seed',0,'--n-seeds',2,
                    '--variants',*variants,'--cache',cache,'--save-dir',weights,
                    '--csv',root/(experiment + '_geometry_train.csv'),
                    *(['--curve',root/(experiment+'_curve.csv')] if experiment in ('v106','v109') else [])]
    if experiment=='v101':
        for seed in (0,1):
            yield 'pairing_'+str(seed),['diagnose_priorocc_v8.py',
                  Path('work_dirs/v90_spatial')/f'Real_v90_early_{seed}.pth',
                  *(weights/f'{v}_{seed}.pth' for v in variants),'--fold',5,'--cache',replay,
                  '--out',root/f'v101_pairing_{seed}.csv']
    cases = []
    for variant in variants:
        key = variant[5:]
        folder = root/key
        cases.append(folder)
        w = [weights/f'{variant}_{s}.pth' for s in (0,1)]
        yield key+'_fit', ['forecast_paths.py',*w,'--cache',cache,'--out',folder,'--methods',
                           'current','dual','flux','--with-fixed','--ego','acceleration']
        yield key+'_rgb', ['stream_priorocc.py','--checkpoint',w[0],'--routes',folder/(w[0].stem+'.json'),
                           '--cache',replay,'--method','all_paths','--out',root/(key+'_rgb')]
        yield key+'_motion', ['audit_path_motion.py',*w,'--cache',replay,'--paths',folder,
                              '--out',root/(key+'_motion')]
    refs = [root/'v85_teacher_acc',root/'v86_surface',root/'v90_early']
    if experiment == 'v98':
        refs.extend([root/'v96_both',root/'v97_prior'])
    if experiment == 'v100':
        refs = [root/'v97_supervise',root/'v97_prior',root/'v98_layout',root/'v90_early']
    if experiment == 'v101':
        refs = [root/'v98_layout',root/'v100_repair',root/'v96_both',root/'v90_early']
    if experiment == 'v105':
        refs = [root/'v98_layout',root/'v101_assign',root/'v90_early',root/'v96_both']
    if experiment == 'v106':
        refs = [root/'v98_layout',root/'v103_early',root/'v103_add',root/'v96_both']
    if experiment == 'v109':
        refs = [root/'v96_both',root/'v106_plain',root/'v106_binary']
    if experiment == 'v110':
        refs = [root/'v96_both',root/'v106_edge',root/'v106_plain']
    if experiment in ('v111','v112'):
        refs = [root/'v98_layout',root/'v106_plain',root/'v96_both']
    if experiment=='v113':
        refs = [root/'v96_both',root/'v109_shift',root/'v106_plain',root/'v109_both']
    if experiment=='v115':
        refs = [root/'v96_both',root/'v109_both',root/'v112_plain']
    if experiment=='v117':
        refs = [root/'v96_both',root/'v106_plain',root/'v109_shift',root/'v109_both']
    yield 'report', ['report_priorocc_joint.py',*refs,*cases,'--out',report_path(experiment),'--leave-one-out']
    own_control = experiment in ('v106','v110','v112','v115')
    base = cases[0] if own_control else refs[-1]
    compared = cases[1:] if own_control else cases
    yield 'classes', ['decompose_priorocc_iou.py',base/'fixed_flux',
                      *(x/'fixed_flux' for x in compared),'--out',root/(experiment + '_iou.csv')]
    yield 'manifest', ['check_student_manifest.py',
                       *(weights/f'{v}_{s}.pth' for v in variants for s in (0,1)),
                       '--cache',Path('work_dirs/v86_rgb.pt') if experiment=='v100' else replay,
                       '--out',root/(experiment + '_manifest.json')]
    if experiment in ('v100','v101','v105','v106','v109','v110','v111','v112','v113','v115','v117'):
        yield 'geometry', ['audit_geometry_change.py',base/'fixed_flux',
                           *(x/'fixed_flux' for x in compared),'--out',root/(experiment + '_geometry_change')]
        for v in (['Real_v96_both',*variants] if experiment=='v105' else variants):
            key = v[5:]
            stem = v+'_0'
            model_dir = Path('work_dirs/v96_geometry') if v=='Real_v96_both' else weights
            yield key+'_end',['bench_live_prior.py','--mode','rgb','--cache',
                              replay if experiment=='v101' else 'work_dirs/v86_rgb.pt',
                              '--checkpoint',model_dir/(stem+'.pth'),'--routes',root/key/(stem+'.json'),
                              '--out',root/(('v105_control' if v=='Real_v96_both' else key)+'_end_rgb.json')]
        if experiment in ('v111','v112','v115'):
            cores = {'v111':('Real_v111_joint',),'v112':('Real_v112_plain','Real_v112_both'),
                     'v115':('Real_v115_transport',)}[experiment]
            for model in cores:
                yield model[5:]+'_b4',['check_camera_core.py','--variant',model,'--batch',4,
                                       '--out',root/(model[5:]+'_b4.json')]
        yield 'tests',['-m','pytest','-q','tests','--disable-warnings','--tb=short']
    if experiment in ('v97', 'v98','v101'):
        for v in (['Real_v90_early', *variants] if experiment == 'v97' else variants):
            ref = v == 'Real_v90_early'
            directory = Path('work_dirs/v90_spatial') if ref else weights
            source = Path('work_dirs/v86_rgb.pt') if ref else replay
            tag = 'v97_baseline' if ref else v[5:]
            yield tag + '_ranges', ['audit_prior_ranges.py',
                                    *(directory/f'{v}_{s}.pth' for s in (0, 1)),
                                    '--cache',source,'--paths',root/v[5:],
                                    '--out',root/(tag + '_ranges.csv')]
        if experiment=='v101':
            yield 'range_report',['report_prior_ranges.py',root/'v97_baseline_ranges.csv',
                                  root/'v98_layout_ranges.csv',
                                  *(root/(v[5:]+'_ranges.csv') for v in variants),
                                  '--base','Real_v90_early','--out',root/'v101_ranges_summary.csv']


def run(args, stages_fn=stages):
    jobs = list(stages_fn(args.experiment))
    first = [k for k,_ in jobs].index(args.start)
    if getattr(args, 'train_only', False):
        if first != 0 or jobs[0][0] != 'train':
            raise ValueError('Use --train-only only at the beginning of a fresh run')
        jobs = jobs[:1]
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
            entry = '-m' if cmd[0]=='-m' else str(Path('tools/eval')/cmd[0])
            result = subprocess.run([sys.executable,'-u',entry,
                                     *map(str,cmd[1:])],env=env,stdout=log,stderr=subprocess.STDOUT)
            print('END',key,result.returncode,round(time.monotonic()-tick,3),file=log,flush=True)
            print(key,result.returncode,flush=True)
            result.check_returncode()


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment',choices=GROUPS,default='v95')
    cli.add_argument('--start',default='train')
    cli.add_argument('--train-only',action='store_true',help='Run spatial fitting only before scheduling forecasts')
    cli.add_argument('--log',type=Path)
    cli.add_argument('--list',action='store_true')
    run(cli.parse_args())
