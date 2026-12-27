"""Exercise causal reads in the actual v164 observation iterator with CPU sentinels.

A tagged feature and a one-cell spatial output replace CUDA inference. Inputs
come from the original six-scene fit pool in the exact held sequence. Extra
future clock, pose, calibration, RGB or supervision reads fail immediately.
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import resource
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src, capture_v154 as capture


class Gate:
    """Only explicitly enabled positions are visible in this read-only view."""
    def __init__(self, values):
        self.values = values
        self.reads = []
        self.allowed = set()

    def allow(self, indices):
        self.reads = []
        self.allowed = set(indices)

    def __getitem__(self, key):
        positions = key if isinstance(key, list) else [key]
        src.check(all(isinstance(i, int) and i in self.allowed for i in positions),
                  'Out-of-scope observation')
        self.reads.extend(positions)
        return self.values[key]


class Tag:
    """No device transfer occurs in the CPU audit."""
    def __init__(self, index):
        self.index = index

    def to(self, device):
        return self.index


def check_replay(pack, ids, clock):
    from tools.eval import forecast_paths as fp, path_kernel, audit_rgb_coupling as replay

    scenes = [pack['scenes'][i] for i in ids]
    views = dict(scenes=pack['scenes'], gt_paths=pack['gt_paths'])
    views.update({k: Gate(pack[k]) for k in ('K', 's2e', 'prev2cur')})
    views['feats'] = Gate([Tag(i) for i in range(len(clock))])
    times = Gate(clock)
    written = []
    first = 0
    previous = None

    def spatial(index, prior, point, state, pose):
        src.check(index == current and prior is None and point == current,
                  'Unexpected input source')
        src.check((state is None) == first and (pose is None) == first, 'Uncleared state')
        if not first:
            src.check(state == current-1 and torch.equal(pose, pack['prev2cur'][current]),
                      'Unexpected motion or cached feature')
        logits = torch.zeros(1, 1, 1, 1, 18)
        logits[..., current % 17] = 10
        return logits, None, None, current

    def rays(extrinsic, intrinsic, device):
        src.check(torch.equal(extrinsic, pack['s2e'][current]) and
                  torch.equal(intrinsic, pack['K'][current]), 'Unexpected calibration')
        return current

    def emit(obs, motion, config, first):
        nonlocal previous
        a, b = obs
        src.check(first == (length == 0) and int(b.argmax()) == current % 17,
                  'Prediction belongs to another frame')
        src.check(not bool(a.any()) if first else torch.equal(previous, a),
                  'Unexpected posterior history')
        if length == 0:
            np.testing.assert_array_equal(motion, np.eye(4))
        if length == 1:
            np.testing.assert_array_equal(motion, pack['prev2cur'][current].numpy())
        previous = b
        return torch.tensor([current], dtype=torch.long)

    def fake_times(_):
        return times

    model = SimpleNamespace(variant='Real_v96_both', requires_prior=False, forward_frame=spatial)
    core = SimpleNamespace(spatial=model, head=None)
    with patch.object(fp, 'frame_times', fake_times), patch.object(
            fp.tr.bench, 'make_frustum_ego', rays), patch.object(
            path_kernel, 'prepare', return_value=None), patch.object(path_kernel, 'predict', emit):
        stream = iter(replay.replay(core, views, ids, scenes, torch.empty(1, dtype=torch.long)))
        length = 0
        for j, current in enumerate(ids):
            first = j == 0 or scenes[j] != scenes[j-1]
            length = 0 if first else length+1
            for key in ('K', 's2e', 'feats'):
                views[key].allow([current])
            recent = ids[j-2:j+1] if length >= 2 else []
            times.allow(recent)
            steps = [] if first else ([current] if length == 1 else recent[1:])
            views['prev2cur'].allow(steps)
            k, token, pred = next(stream)
            src.check(j == k and int(pred[0]) == current and
                      token == Path(pack['gt_paths'][current]).parent.name, 'Misassigned prediction')
            src.check(all(views[key].reads == [current] for key in ('K', 's2e', 'feats')),
                      'Skipped or repeated input')
            src.check(times.reads == recent and set(views['prev2cur'].reads) == set(steps),
                      'Incorrect odometry history')
            written.append(dict(scene=scenes[j], frame=current, reset=int(first),
                                images=1, poses='|'.join(map(str, steps)),
                                clocks='|'.join(map(str, recent))))
        src.check(next(stream, None) is None, 'Extra frame')
    return written


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from tools.eval import forecast_paths as fp
    from tools.eval.check_student_windows import reference_motion
    names, tokens, anchors = src.chronology(src.RAW)
    logs, raw = capture.metadata(tokens)
    data = src.load(src.BASE/'v86_rgb.pt')
    pack = {k: data[k] for k in ('K', 's2e', 'scenes', 'gt_paths', 'has_prev')}
    pack['prev2cur'] = reference_motion(pack)
    src.check(pack['scenes'] == names and [Path(s).parent.name for s in pack['gt_paths']] == tokens,
              'Mismatched input order')
    clock = fp.frame_times(pack)
    src.check(clock == [r[capture.TOP][0]['timestamp']/1.e6 for r in raw],
              'Clock not derived from observed timestamps')
    reads = []
    for fold in src.PAIRS:
        _, _, ids, _ = src.partition(names, anchors, fold)
        reads.extend(dict(fold=fold, **r) for r in check_replay(pack, ids, clock))
    src.check(len(reads) == 242 and sum(r['reset'] for r in reads) == 6, 'Incomplete replay')
    print('Verified', len(reads), 'causal tag reads and six resets', flush=True)
    hist, checks = src.target_bank(src.RAW, names, tokens)
    train = src.probe_windows(pack, names, tokens, anchors, checks, hist)
    print('Verified scoped window and target access', flush=True)
    rows, _, _, pixels, cameras = capture.align(names, tokens, raw, logs, data)
    stats = capture.audit_shards(raw, pixels, cameras, data, tokens, anchors)
    src.check(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    out.mkdir(parents=True, exist_ok=False)
    src.save(out/'reads.csv', reads)
    src.save(out/'guards.csv', train)
    src.save(out/'images.csv', rows)
    result = dict(**stats, num_resets=sum(r['reset'] for r in reads), cameras=len(rows)*6,
                  complete_acceleration=sum(bool(r['clocks']) for r in reads),
                  supervised_anchors=len(anchors), steps_per_window=5,
                  image_sha_matches_v154=src.sha(out/'images.csv') == src.sha(
                      src.ROOT/'v154_capture'/'capture.csv'),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=src.ROOT/'v167_access')
    run(ap.parse_args().out)
