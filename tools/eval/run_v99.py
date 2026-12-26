"""Optional matched route fitting and real windows for RGB-only camera students."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.run_v95 import run


def stages(experiment='v99'):
    root = Path('experiment_reports')
    cache = Path('work_dirs/mini_aligned.pt')
    weights = [Path('work_dirs/v100_geometry')/f'Real_v100_repair_{s}.pth' for s in range(2)]
    ref = root/'v100_repair'
    decisions = root/(experiment+'_decisions')
    cases = [decisions/x for x in ('independent','locked','joint')]
    yield 'tests',['-m','pytest','-q','tests','--disable-warnings','--tb=short']
    yield 'fit',['fit_prior_decisions.py',*weights,'--reference',ref,'--cache',cache,'--out',decisions]
    yield 'report',['report_priorocc_joint.py',root/'v90_early',ref,*cases,
                    '--out',root/(experiment+'_joint'),'--leave-one-out']
    for key, script, suffix in [('geometry','audit_geometry_change','_geometry_change'),
                                ('classes','decompose_priorocc_iou','_iou.csv')]:
        yield key,[script+'.py',ref/'fixed_flux',*(c/'fixed_flux' for c in cases),
                   '--out',root/(experiment+suffix)]
    windows = root/(experiment+'_window')
    for key,name,source in [('surface','Real_v100_surface','work_dirs/v86_rgb.pt'),
                            ('prior','Real_v100_prior',cache),('repair','Real_v100_repair',cache)]:
        opts = ['--mode','fixed_4d','--student',name,'--cache',source]
        for b in [2,4]:
            run_id = f'{key}_b{b}'
            yield run_id,['bench_priorocc_window.py',*opts,'--batch',b,'--warmup',8,
                          '--windows',32,'--recompute','--prefetch',4,'--check-resume',
                          '--out',windows/run_id]
        yield key+'_restart',['check_window_restart.py',*opts,'--batch',4,
                              '--out',windows/(key+'_process_restart.json')]
    for c in cases:
        tag = experiment+'_'+c.name
        yield tag+'_rgb',['stream_priorocc.py','--checkpoint',weights[0],'--routes',c/(weights[0].stem+'.json'),
                          '--cache',cache,'--method','all_paths','--out',root/(tag+'_rgb')]
        yield tag+'_motion',['audit_path_motion.py',*weights,'--cache',cache,'--paths',c,
                             '--out',root/(tag+'_motion')]


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.set_defaults(experiment='v99')
    cli.add_argument('--start',default='tests')
    cli.add_argument('--log',type=Path)
    cli.add_argument('--list',action='store_true')
    run(cli.parse_args(),stages)
