"""One fresh interpreter per spatial recipe with persistent per-stage output."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(tag):
    root = Path('experiment_reports')/tag
    if tag=='v152':
        yield 'boundary',['-m','pytest','-q','tests/test_lift_inference_v152.py','--disable-warnings','--tb=short']
        yield 'paired',['bench_rgb_lift_v152.py','--out',root]
        return
    if tag=='v147':
        yield 'crossfit',['outer_camera_v147.py','--out',root]
        return
    if tag=='v164':
        yield 'crossfit',['outer_camera_v164.py','--out',root]
        return
    if tag in ('v146','v148','v149','v150','v156','v158','v160','v165','v166'):
        from tools.eval.train_matched_student import setup, comparator
        spec,_ = setup(tag)
        yield 'train',['train_matched_student.py',tag,*(['--references'] if tag=='v146' else [])]
        if tag=='v156':
            yield 'matched',['report_priorocc_joint.py',root.parent/'v131/open',root.parent/'v143/winner',
                             *(root/m for m in spec.ARMS),'--out',root/'matched','--leave-one-out']
        if tag=='v160':
            yield 'matched',['report_priorocc_joint.py',root.parent/'v131/open',root.parent/'v148/local',
                             root/'protect','--out',root/'matched','--leave-one-out']
        yield 'sensitivity',['replicate_v120.py',root.parent/'v143/winner' if tag=='v156' else comparator(tag),
                              *(root/m for m in spec.ARMS),'--counts-only','--out',root/'recomputed']
        return
    if tag=='v145':
        yield 'coupling',['audit_rgb_coupling.py','--out',root]
        return
    if tag in ('v141','v143'):
        baseline = root.parent/'v131'
        teacher = tag=='v141'
        base = baseline/('teacher' if teacher else 'open')
        arms = ('soft','group','row') if teacher else ('mute','now','winner','joint')
        yield 'train',['train_joint_trials.py',tag]
        yield 'classes',['decompose_priorocc_iou.py',base/'fixed_flux',
                         *(root/a/'fixed_flux' for a in arms),'--out',root/'iou.csv']
        if teacher:
            folders = [root/'group',root/'row',root/'soft',base,baseline/'open']
        else:
            folders = [base,*(root/a for a in arms)]
        yield 'sensitivity',['replicate_v120.py',*folders,'--counts-only','--out',root/'recomputed']
        return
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
    ap.add_argument('experiment',choices=('v136_motion','v137','v139','v140','v141','v142','v143','v145','v146','v147','v148','v149','v150','v152','v156','v158','v160','v164','v165','v166'))
    ap.add_argument('--log',type=Path)
    ap.add_argument('--start')
    ap.add_argument('--list',action='store_true')
    args = ap.parse_args()
    if args.start is None:
        args.start = next(stages(args.experiment))[0]
    run_v95.run(args,stages)
