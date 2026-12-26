"""Run the paired decision and real-image tests using the existing log runner."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(tag):
    store = Path('experiment_reports')
    out = store/tag
    if tag=='v132':
        reference = store/'v116'
        yield 'mix',['cross_decision.py','--out',out]
        yield 'classes',['decompose_priorocc_iou.py',reference/'independent/fixed_flux',
                         reference/'coupled/fixed_flux',out/'ci/fixed_flux',out/'ic/fixed_flux',
                         out/'agree/agreement','--out',out/'iou.csv']
        yield 'sensitivity',['replicate_v120.py',out/'ci',reference/'coupled',reference/'independent',
                             store/'v96_both','--counts-only','--out',out/'recomputed']
        weights = [Path('work_dirs/v109_geometry')/f'Real_v109_both_{s}.pth' for s in (0,1)]
        yield 'ci_motion',['audit_path_motion.py',*weights,'--cache','work_dirs/v86_rgb.pt',
                           '--paths',out/'ci','--out',out/'ci_motion']
        yield 'ci_rgb',['stream_priorocc.py','--checkpoint',weights[0],
                        '--routes',out/'ci'/(weights[0].stem+'.json'),'--cache','work_dirs/v86_rgb.pt',
                        '--method','all_paths','--out',out/'ci_rgb']
    elif tag=='v131':
        yield 'train',['train_camera_mini.py','--out',out]
        yield 'classes',['decompose_priorocc_iou.py',out/'before/fixed_flux',
                         out/'locked/fixed_flux',out/'open/fixed_flux',out/'teacher/fixed_flux',
                         '--out',out/'iou.csv']
        yield 'sensitivity',['replicate_v120.py',out/'open',out/'locked',out/'before',out/'teacher',
                             '--counts-only','--out',out/'recomputed']
    else:
        raise ValueError(tag)
    yield 'tests',['-m','pytest','-q','tests/test_mini_scores.py','tests/test_rgb_archive.py',
                   'tests/test_priorocc_student_window.py','--disable-warnings','--tb=short']


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=('v131','v132'))
    ap.add_argument('--start')
    ap.add_argument('--log',type=Path)
    ap.add_argument('--list',action='store_true')
    args = ap.parse_args()
    if args.start is None:
        args.start = next(stages(args.experiment))[0]
    run_v95.run(args,stages)
