"""Run a matched causal RGB study with fresh per-study logs and a count audit."""
from argparse import ArgumentParser
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95, train_causal_camera as train


def stages(tag):
    spec,_ = train.identity(tag)
    root = Path('experiment_reports')/tag
    yield 'train',['train_causal_camera.py',tag]
    yield 'sensitivity',['replicate_v120.py',train.REFERENCE,*(root/m for m in spec.ARMS),
                         '--counts-only','--out',root/'recomputed']


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--start',choices=('train','sensitivity'),default='train')
    parser.add_argument('--log',type=Path)
    parser.add_argument('--list',action='store_true')
    run_v95.run(parser.parse_args(),stages)
