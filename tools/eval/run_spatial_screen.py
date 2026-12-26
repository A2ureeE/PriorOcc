"""Compact matched experiment runner for a frozen camera encoder.

Fit all candidate geometry models and all causal readouts before spending
time on detailed JPEG, detector and track replays. Keep seed lists explicit.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95

EXPERIMENTS = {
    'v123':dict(
        cases={
            'mirror':('v96_both',('--orientation','mirror')),
            'orbit':('v96_both',('--orientation','orbit')),
            'mentor':('v109_both',('--orientation','orbit')),
            'joint':('v111_joint',('--orientation','orbit'))},
        refs=('v96_both','v109_both','v111_joint'),seeds=(0,1)),
    'v125':dict(
        cases={k:('v125_'+k,()) for k in ('layers','pooled','wrong','shallow')},
        refs=('v109_both','v96_both','v111_joint'),seeds=(0,1)),
    'v126':dict(
        cases={k:('v96_both',('--temporal',k)) for k in ('future','guard','strict','now')},
        refs=('v96_both','v109_both'),seeds=(0,1)),
    'v127':dict(
        cases={k:('v127_'+k,()) for k in ('soft','wrong','masked','hard')},
        refs=('v96_both','v109_both','v113_rank','v117_within'),seeds=(0,1)),
    'v128':dict(
        cases={k:('v128_'+k,()) for k in ('center','reverse','direct','permuted')},
        refs=('v96_both','v109_both','v111_joint'),seeds=(0,1)),
    'v135':dict(
        cases={k:('v135_'+k,()) for k in ('joint','depth','equal','reverse')},
        refs=('v96_both','v109_both'),seeds=(0,1)),
    'v138':dict(
        cases={k:('v138_'+k,()) for k in ('stop','row','ordinary','tied')},
        refs=('v109_both','v96_both','v127/soft','v127/wrong'),seeds=(0,1)),
    'v115':dict(
        cases={k:('v115_'+k,()) for k in ('group','transport','rotated','label','simple')},
        refs=('v96_both','v109_both','v112_plain'),seeds=(0,1)),
}


def weights(tag,arm):
    name,_ = EXPERIMENTS[tag]['cases'][arm]
    return [Path('work_dirs')/tag/arm/f'Real_{name}_{s}.pth' for s in EXPERIMENTS[tag]['seeds']]


def stages(tag):
    cfg = EXPERIMENTS[tag]
    cases = cfg['cases']
    seeds = cfg['seeds']
    if tuple(range(min(seeds),max(seeds)+1))!=seeds or len(seeds)<2:
        raise ValueError('Use consecutive paired seed ids')
    store = Path('experiment_reports')
    root = store/tag
    cache = Path('work_dirs/v86_rgb.pt')
    for arm,(name,extra) in cases.items():
        ckpts = weights(tag,arm)
        online = root/(arm+'_online')
        if '--temporal' in extra:
            extra = (*extra,'--online',online)
        yield arm+'_train',['eval_real_nuscenes_v7.py','--fold',5,'--first-seed',seeds[0],
              '--n-seeds',len(seeds),'--variants','Real_'+name,'--cache',cache,
              '--save-dir',ckpts[0].parent,'--csv',root/(arm+'_train.csv'),*extra]
        yield arm+'_fit',['forecast_paths.py',*ckpts,'--cache',cache,'--out',root/arm,
                          '--methods','current','dual','flux','--with-fixed','--ego','acceleration']
        if '--temporal' in extra and 'now' not in extra:
            yield arm+'_online',['forecast_paths.py',*ckpts,'--cache',cache,'--out',online,'--evaluate-only']
    folders = [*(store/ref for ref in cfg['refs']),*(root/key for key in cases)]
    folders.extend(root/(arm+'_online') for arm,(_,args) in cases.items()
                   if '--temporal' in args and 'now' not in args)
    if len({f.name for f in folders})!=len(folders) or (root/'summary') in folders:
        raise ValueError('Duplicate comparison path')
    yield 'report',['report_priorocc_joint.py',*folders,'--seeds',*seeds,
                    '--out',root/'summary','--leave-one-out']
    yield 'classes',['decompose_priorocc_iou.py',*(p/'fixed_flux' for p in folders),
                     '--seeds',*seeds,'--out',root/'iou.csv']
    for arm in cases:
        yield arm+'_manifest',['check_student_manifest.py',*weights(tag,arm),
                               '--cache',cache,'--out',root/(arm+'_manifest.json')]


def replay(tag,arms):
    root = Path('experiment_reports')/tag
    cache = Path('work_dirs/v86_rgb.pt')
    for arm in arms:
        ckpts = weights(tag,arm)
        route = root/arm/(ckpts[0].stem+'.json')
        yield arm+'_rgb',['stream_priorocc.py','--checkpoint',ckpts[0],'--routes',route,
                          '--cache',cache,'--method','all_paths','--out',root/(arm+'_rgb')]
        yield arm+'_motion',['audit_path_motion.py',*ckpts,'--cache',cache,
                             '--paths',root/arm,'--out',root/(arm+'_motion')]
        yield arm+'_jpeg',['bench_live_prior.py','--mode','rgb','--cache',cache,
                           '--checkpoint',ckpts[0],'--routes',route,
                           '--out',root/(arm+'_jpeg.json')]


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=EXPERIMENTS)
    ap.add_argument('--replay',nargs='+')
    ap.add_argument('--start')
    ap.add_argument('--log',type=Path)
    ap.add_argument('--list',action='store_true')
    args = ap.parse_args()
    if args.replay:
        if any(a not in EXPERIMENTS[args.experiment]['cases'] for a in args.replay):
            ap.error('Unknown replay')
        if args.log is None:
            args.log = Path('work_dirs')/(args.experiment+'_'+'_'.join(args.replay)+'_replay.log')
        fn = lambda tag:replay(tag,args.replay)
    else:
        fn = stages
    if args.start is None:
        args.start = next(fn(args.experiment))[0]
    run_v95.run(args,fn)
