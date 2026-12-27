"""Log registered raster trials plus count-only sensitivity for every arm."""
from argparse import ArgumentParser
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95, train_v196 as t


def stages(tag):
    if tag!='v196':
        raise ValueError('Expected v196')
    spec,_ = t.driver.identity(tag)
    yield 'train',['train_v196.py']
    yield 'sensitivity',['replicate_v120.py',t.driver.REFERENCE,*(t.ROOT/m for m in spec.ARMS),
                         '--counts-only','--out',t.ROOT/'recomputed']


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--start',choices=('train','sensitivity'),default='train')
    cli.add_argument('--list',action='store_true')
    cli.add_argument('--log',type=Path)
    cli.set_defaults(experiment='v196')
    run_v95.run(cli.parse_args(),stages)
