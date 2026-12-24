"""Intervene only at inference, without changing training examples or weights."""
import argparse
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch

video = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_history_surface.py'))))
bench, ray = video.bench, video.ray
TRAIN, TEST = video.TRAIN, range(192000, 192064)
MODES = ('none', 'full', 'no_support', 'no_drop')
NOISE = (*video.NOISE, 'wrong', 'partial')
PAIRS = [('none', 'full'), ('no_support', 'full'), ('no_drop', 'full')]


def inputs(p, q, condition):
    if condition != 'partial':
        return bench.corrupt(p, q, 'missing' if condition in ('persistent', 'wrong') else condition)
    # Class failure confined to the left half. Other instances may remain visible.
    _, erased = bench.corrupt(p, q, 'missing')
    out = q.clone()
    out[..., :q.size(3)//2] = erased[..., :q.size(3)//2]
    return p, out


def dataset(ids, mode, condition, *, training=False):
    if training:
        # The only training path, regardless of the requested intervention.
        return video.dataset(ids, 'current', 'clean')
    source = iter(ids)
    def read(now, sides):
        if mode != 'none':
            old = video.previous(next(source), condition)
            now = ray.recover_prior(now, old, limit_drop=mode != 'no_drop',
                                    preserve_mass=mode != 'no_support')
        return bench.read('balanced', now, sides)
    return video.study.prepare(ids, 'subcell-balanced-lean', condition, perturbed=True, dense=True,
                               volume=True, input_transform=lambda p, q: inputs(p, q, condition),
                               surface_reader=read)


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('modes', nargs='*')
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    if (not args.modes and not args.summary) or set(args.modes)-set(MODES):
        parser.error('Specify modes from ' + ', '.join(MODES))
    args.directory.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        bench.run(mode, args.directory, prepare=dataset, train_ids=TRAIN,
                  test_ids=TEST, conditions=NOISE, train_data=lambda: dataset(TRAIN, mode, 'clean', training=True))
    if args.summary:
        bench.summarize(args.directory, args.summary, modes=MODES, pairs=PAIRS, train_ids=TRAIN,
                        test_ids=TEST, conditions=NOISE)
