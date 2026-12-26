"""Train the v13.0 spatial student with v14.5 ray averaging in the forward and backward graph."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import verify_motion_v130 as verify
from tools.eval import audit_live_pairing as audit
from tools.eval import audit_rgb_coupling as coupling

s = verify.s
m, b, probe = s.m, s.bench, s.probe
ROOT = Path('experiment_reports')


def now():
    return datetime.now(timezone.utc).isoformat()


def max_memory():
    """Linux ru_maxrss is KiB. Stop before reaching the 3 GB resident budget."""
    high = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if high > 2_890_000_000:
        raise MemoryError(f'Reached resident guard at {high} bytes')
    return high


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def flat(q, mass, pixel, count, column, n_column):
    return coupling.intervene('ray', q, mass, pixel, count, column, n_column)


class TrainHook:
    """Do not detach the marginal. Verify gradients on the first three actual updates."""
    def __init__(self):
        self.calls = 0
        self.initial = []
        self.begin = time.monotonic()

    def __call__(self, q, mass, pixel, count, column, n_column):
        self.calls += 1
        result = flat(q, mass, pixel, count, column, n_column)
        if not all(t.requires_grad for t in (q, mass, result)):
            raise ValueError('Detached semantic or depth input')
        if self.calls <= 3:
            with torch.no_grad():
                err = torch.zeros(count, q.shape[1], dtype=torch.float64)
                err.index_add_(0, pixel, (result.double()-q.double())*mass[:, None].double())
                record = dict(step=self.calls, live=len(q), mass_error=float(err.abs().max()),
                              delta_max=float((result-q).abs().max()))
                self.initial.append(record)
            def inspect(name):
                def check(gradient):
                    norm = float(gradient.detach().norm())
                    if not 0. < norm < float('inf'):
                        raise ValueError(f'Missing gradient at {name}')
                    record[name] = norm
                return check
            q.register_hook(inspect('q_grad'))
            mass.register_hook(inspect('mass_grad'))
            result.register_hook(inspect('flat_grad'))
        high = max_memory()
        if self.calls in (1, 9, 25) or self.calls % 81 == 0:
            print('step', self.calls, 'elapsed', round(time.monotonic()-self.begin, 2),
                  's, peak MB', round(high/1.e6), flush=True)
        return result


def run(seed, out, fold='A'):
    if out.exists():
        raise FileExistsError(out)
    start, clock = now(), time.monotonic()
    m.initialize(seed)
    torch.set_num_interop_threads(1)
    root = ROOT / f'v130_spatial_{fold}_{seed}'
    reference = json.loads((root/'student.json').read_text())
    if reference['sha256'] != probe.digest(root/'student.pth'):
        raise ValueError('Mismatched original spatial checkpoint')
    d = m.load_data()
    recipe = s.protocol_for(d, fold, seed)
    changed = verify.changes(reference['protocol'], recipe)
    if (recipe['epochs'] != 6 or recipe['student'] != 'Real_v109_both'
            or recipe['device'] != 'cpu' or recipe['threads'] != 1):
        raise ValueError('Unexpected spatial recipe')
    Model = b.RealV7BenchModel
    m.initialize(seed)
    expected = fingerprint(Model(probe.MODEL, d.pack['depth_w'], d.pack['depth_b']))
    hook = TrainHook()

    def with_flat(*args, **kwargs):
        model = Model(*args, **kwargs)
        if fingerprint(model) != expected or getattr(model, 'live_transform', None) is not None:
            raise ValueError('Different initialization or active intervention')
        model.live_transform = hook
        return model

    out.mkdir(parents=True)
    files = [Path(__file__), Path(audit.__file__), Path(coupling.__file__), Path(verify.__file__),
             root/'student.json', root/'training.json', root/'routes.json']
    protocol = dict(original=recipe, reference=str(root), changed_sources=changed,
                    intervention='ray on retained support, training and inference',
                    init_sha256=expected, hashes={str(p): probe.digest(p) for p in files})
    probe.write_json(out/'protocol.json', dict(protocol, started=start, argv=sys.argv))
    print('verified initialization and protocol', fold, seed, max_memory(), flush=True)
    # Reuse the actual v13.0 optimizer, loss, seed, scheduler and sample order.
    with patch.object(b, 'RealV7BenchModel', with_flat):
        model = s.fit_student(d, recipe, out)
    model.live_transform = flat
    meta = json.loads((out/'training.json').read_text())
    old = json.loads((root/'training.json').read_text())
    same = {key: meta[key] == old[key] for key in ('updates', 'weights', 'parameters')}
    if (not all(same.values()) or hook.calls != 6*len(recipe['train'])
            or not all('flat_grad' in r and 'q_grad' in r and 'mass_grad' in r and r['mass_error'] < 1.e-5
                       for r in hook.initial)):
        raise ValueError('Failed recipe or backward check')
    s.save_student(model, protocol, out)
    result = dict(started=start, ended=now(), elapsed_s=time.monotonic()-clock, max_rss_bytes=max_memory(),
                  calls=hook.calls, initial=hook.initial, matched=same, initial_state=expected,
                  final_state=fingerprint(model))
    probe.write_json(out/'audit.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', choices=tuple(m.FOLDS), default='A')
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.out, args.fold)
