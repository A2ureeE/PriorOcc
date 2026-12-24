"""Fixed-weight speed and accuracy tradeoff using fresh simulated scenes."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_semantic_footprint.py'))))
s, suite = study.s, study.suite
TEST = range(378000, 378064)


def run(folder, test, train):
    data = study.dataset(train, 'train', 'tri')
    nets = study.probe.g.road.fit(data)
    del data
    for mode in ('tri', 'tri_trim'):
        result = dict(train=np.array(train), test=np.array(test))
        anchor = {}
        for case in study.CASES:
            data = study.dataset(test, case, mode)
            result.update(suite.evaluate(nets, data, test, case, anchor))
            print(mode, case, flush=True)
            del data
        np.savez_compressed(folder/f'footprint_{mode}.npz', **result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--repeat', action='store_true')
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    ids = range(376000, 376048) if args.repeat else study.TRAIN
    test = range(379000, 379064) if args.repeat else TEST
    run(args.folder, test, ids)
    suite.summarize(args.folder, args.output, ('tri', 'tri_trim'), prefix='footprint',
                    train=ids, test=test, extra=[], reference='tri')
