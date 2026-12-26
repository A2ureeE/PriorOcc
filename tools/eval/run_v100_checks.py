"""Self-predicted camera probes, real windows and matched decision readouts."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.run_v95 import run


def stages(experiment='v100_checks'):
    root = Path('experiment_reports')
    cache = Path('work_dirs/mini_aligned.pt')
    weights = [Path('work_dirs/v100_geometry')/f'Real_v100_repair_{s}.pth' for s in range(2)]
    ref = root/'v100_repair'
    decisions = root/(experiment+'_decisions')
    cases = [decisions/x for x in ('independent','locked','joint')]
    rgb = Path('work_dirs/v86_rgb.pt')
    # Optional --start extract captures existing backbone activations for v10.1.
    # Ordinary validation starts at surface_ranges and does not need them.
    yield 'extract',['prepare_prior_scales.py']
    ranges = [root/'v97_baseline_ranges.csv',root/'v98_layout_ranges.csv']
    for key in ('surface','prior','repair'):
        folder = root/('v100_'+key)
        ckpt = [Path('work_dirs/v100_geometry')/f'Real_v100_{key}_{s}.pth' for s in range(2)]
        ranges.append(root/(experiment+'_'+key+'_ranges.csv'))
        yield key+'_ranges',['audit_prior_ranges.py',*ckpt,'--cache',rgb,'--paths',folder,'--out',ranges[-1]]
        yield key+'_step',['check_priorocc_v7_images.py',ckpt[0],'--bf16-encoder',
                           '--json',root/(experiment+'_'+key+'_step.json')]
    yield 'ranges',['report_prior_ranges.py',*ranges,'--base','Real_v90_early',
                    '--out',root/(experiment+'_ranges_summary.csv')]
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
    cli.set_defaults(experiment='v100_checks')
    cli.add_argument('--start',default='surface_ranges')
    cli.add_argument('--log',type=Path)
    cli.add_argument('--list',action='store_true')
    run(cli.parse_args(),stages)
