"""Matched fixed-budget training and decision replay on frozen v109 RGB weights."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(tag):
    if tag!='v116':
        raise ValueError(tag)
    store = Path('experiment_reports')
    out = store/tag
    cache = Path('work_dirs/v86_rgb.pt')
    weights = [Path('work_dirs/v109_geometry')/f'Real_v109_both_{s}.pth' for s in (0,1)]
    modes = ('independent','coupled','soft','exchange','single')
    ref = store/'v109_both'
    yield 'train',['forecast_counterfactual.py',*weights,'--reference',ref,'--out',out]
    yield 'report',['report_priorocc_joint.py',ref,*(out/m for m in modes),
                    '--out',out/'joint','--leave-one-out']
    endpoint = dict.fromkeys(modes,'fixed_flux')
    endpoint['single'] = 'flux'
    yield 'classes',['decompose_priorocc_iou.py',ref/'fixed_flux',
                     *(out/m/endpoint[m] for m in modes),'--out',out/'iou.csv']
    for mode in modes:
        if mode=='independent':
            continue
        name = weights[0].stem
        yield mode+'_rgb',['stream_priorocc.py','--checkpoint',weights[0],
                           '--routes',out/mode/(name+'.json'),'--cache',cache,
                           '--method','all_paths','--out',out/(mode+'_rgb')]
        yield mode+'_motion',['audit_path_motion.py',*weights,'--cache',cache,
                              '--paths',out/mode,'--out',out/(mode+'_motion')]
    yield 'tests',['-m','pytest','-q','tests/test_counterfactual_routes.py','--disable-warnings','--tb=short']


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--start',default='train')
    ap.add_argument('--log',type=Path)
    ap.add_argument('--list',action='store_true')
    ap.set_defaults(experiment='v116')
    run_v95.run(ap.parse_args(),stages)
