"""One fresh interpreter per spatial recipe with persistent per-stage output."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(tag):
    root = Path('experiment_reports')/tag
    if tag=='v142':
        yield 'open',['stream_trained_camera.py','--modes','open','--reuse','--out',root/'open']
        yield 'summary',['report_priorocc_joint.py',root.parent/'v137/open/open_jpeg',
                         root/'open/open_reuse','--out',root/'summary','--leave-one-out']
        return
    if tag=='v136_motion':
        ref = root.parent/'v136'
        for prefix,folder,name,prior in (
                ('base','v96_geometry','v96_both','v96_both'),
                ('mirror','v123/mirror','v96_both','v123/mirror'),
                ('mentor','v109_geometry','v109_both','v109_both')):
            models = [Path('work_dirs')/folder/f'Real_{name}_{s}.pth' for s in (0,1)]
            key = prefix+'_winner'
            yield key,['audit_path_motion.py',*models,'--cache','work_dirs/v86_rgb.pt',
                       '--paths',ref/key,'--out',root/(key+'_motion')]
            yield prefix+'_robust',['replicate_v120.py',ref/key,root.parent/prior,ref/(prefix+'_ci'),
                        ref/(prefix+'_upper'),'--counts-only','--out',root/(prefix+'_robust')]
        return
    if tag=='v139':
        yield 'tests',['-m','pytest','-q','tests/test_consensus_kernel.py','--tb=short','--disable-warnings']
        yield 'consensus',['bench_consensus.py','--out',root]
        return
    groups = []
    if tag=='v137':
        for mode in ('open','teacher','before','locked'):
            yield mode,['stream_trained_camera.py','--modes',mode,'--out',root/mode]
            groups += [root.parent/'v131'/mode,root/mode/(mode+'_jpeg')]
    elif tag=='v140':
        for mode in ('open','teacher'):
            yield mode,['refit_joint_student.py','--modes',mode,'--out',root/mode]
            groups.append(root/mode/(mode+'_refit'))
    else:
        raise ValueError('Unknown study')
    yield 'summary',['report_priorocc_joint.py',*groups,'--out',root/'summary','--leave-one-out']


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=('v136_motion','v137','v139','v140','v142'))
    ap.add_argument('--log',type=Path)
    ap.add_argument('--start')
    ap.add_argument('--list',action='store_true')
    args = ap.parse_args()
    if args.start is None:
        args.start = next(stages(args.experiment))[0]
    run_v95.run(args,stages)
