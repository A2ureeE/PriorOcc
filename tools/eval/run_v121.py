"""Both b4 controls use identical recorded windows. No online teacher."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(tag):
    if tag!='v121':
        raise ValueError(tag)
    for name in ('v96_both','v109_both'):
        yield name,['check_camera_core.py','--variant','Real_'+name,'--batch',4,
                    '--out','experiment_reports/v121_'+name+'_b4.json']
    yield 'tests',['-m','pytest','-q','tests/test_foreground_cache.py',
           'tests/test_priorocc_student_inputs.py','tests/test_camera_gradient_guard.py',
           '--disable-warnings','--tb=short']


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--start',default='v96_both')
    ap.add_argument('--log',type=Path)
    ap.add_argument('--list',action='store_true')
    ap.set_defaults(experiment='v121')
    run_v95.run(ap.parse_args(),stages)
