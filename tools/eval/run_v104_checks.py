"""Run frozen landing probes and real-window GPU checks in a single queue."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


def stages(experiment):
    if experiment != 'v104_checks':
        raise ValueError(experiment)
    root = Path('experiment_reports')
    yield 'landing', ['audit_prior_ranges.py',
                      *(f'work_dirs/v101_geometry/Real_v101_assign_{i}.pth' for i in (0,1)),
                      '--cache','work_dirs/v101_rgb.json','--paths',root/'v101_assign',
                      '--landing','--out',root/'v104_frozen.csv']
    yield 'summary', ['report_prior_ranges.py',root/'v97_baseline_ranges.csv',
                      root/'v104_frozen.csv','--out',root/'v104_summary.csv']
    for b in (2,4):
        yield f'core_b{b}', ['check_camera_core.py','--batch',b,
                             '--out',root/f'camera_core_b{b}.json']
    yield 'boundaries', ['audit_pair_boundaries.py','--compare','cuda',
                         '--out',root/'pair_boundaries.json']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.set_defaults(experiment='v104_checks')
    cli.add_argument('--start', default='landing')
    cli.add_argument('--log', type=Path)
    cli.add_argument('--list', action='store_true')
    run_v95.run(cli.parse_args(), stages)
