"""Frozen current-frame 3D diagnosis. The Oracle modes deliberately use ground truth.

Neither any altered posterior nor any label-derived input may enter the cached
history, checkpoints, or standard evaluation. Outputs are counters only.
"""
from argparse import ArgumentParser
import csv
import gzip
import io
import json
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import oracle_v181 as oracle, probe_v170 as src

ar, fp, bench = src.ar, src.ar.fp, src.bench
audit = src.cross.audit
OUT = Path('experiment_reports/v181')
KINDS = ('joint', 'clean_gate', 'clean_class', 'gt_gate')


def manifest():
    main = (Path(__file__), Path(oracle.__file__), Path(fp.__file__), Path(fp.tr.__file__),
            Path(fp.tr.fc.__file__), Path(fp.ego_motion.__file__), Path(audit.__file__),
            Path('experiment_reports/v150/reflect/counts.csv.gz'))
    return {**src.sources(), **{str(p.resolve().relative_to(Path.cwd())): ar.digest(p) for p in main}}


class Sites:
    """Read the actual accepted tensors, then verify them identically on each replay."""
    def __init__(self):
        self.original = self.output = None
        self.calls = 0

    def at_sites(self, q, mass, pixel, count, depth, xyz):
        if count != 4224 or q.shape != (len(pixel), 17):
            raise ValueError('One complete six-camera lift required')
        self.calls += 1
        view = (q, mass, pixel, depth, xyz)
        if self.original is None:
            self.original = view
            return q
        if self.output is None or not all(torch.equal(x, y) for x, y in zip(self.original, view)):
            raise ValueError('Unexpected depth, coordinate or original probability change')
        return self.output

    def check(self, pts, dp):
        q, mass, pixel, depth, xyz = self.original
        w, p, _, d = src.check.selected(pts, dp, bench.GRID_CFG)
        point = pts.reshape(6, 88, src.HW, 3)[pixel//src.HW, depth, pixel%src.HW]
        if (not all(torch.equal(x, y) for x, y in ((mass, w), (pixel, p), (depth, d), (xyz, point)))
                or self.calls != 1):
            raise ValueError('Support differs from the actual camera projection')


def readout(core, inputs, now, previous, ids, check=False):
    """Evaluate the untouched step-0 head at requested independent sites.

    ids only skips unscored voxels. The full spatial network is evaluated
    in every case. Smoke mode compares against the public CPU path.
    """
    pair, motion, first = next(inputs.observations(now, previous, fp.ego_motion.extrapolate))
    if first:
        pair = (torch.zeros_like(pair[1]), pair[1])
    table = fp.indices(motion, 0, 200, 200, 'cpu')
    labels, occupied = [], []
    for block in ids.split(32768):
        votes = fp.query(pair, table, block)
        cls = core.head(votes, 0)[:, :17].argmax(-1)
        occ = core.head.occupancy(votes, 0).argmax(-1) != 17
        if check and not torch.equal(cls.masked_fill(~occ, 17), core.head.decide(votes, 0)):
            raise ValueError('Semantic and geometry reconstruction changed MAP')
        labels.append(cls)
        occupied.append(occ)
    return torch.cat(labels), torch.cat(occupied)


def matrices(truth, decision, original):
    """Use direct decisions, crossed output gates and the fixed GT support."""
    vals = []
    for cls, occ in (decision, (decision[0], original[1]), (original[0], decision[1]),
                     (decision[0], truth < 17)):
        out = cls.masked_fill(~occ, 17)
        vals.append(torch.bincount(18*truth + out, minlength=324).reshape(18, 18))
    return torch.stack(vals).numpy()


def full_check(core, inputs, logits, previous, ids, decision):
    expected = core._predict(inputs, logits, previous)[0]['occ_current']
    pred = decision[0].masked_fill(~decision[1], 17)
    if not torch.equal(torch.from_numpy(expected).flatten()[ids].long(), pred):
        raise ValueError('Selected readout differs from public prediction')


def one(core, inputs, previous_logits, path, check):
    if (not core.use_history or core.training or getattr(core.spatial, 'live_transform', None) is not None
            or inputs.current.prior is not None or (previous_logits is None) != (inputs.previous is None)):
        raise ValueError('Require one unchanged teacher-free model and clean history')
    start = perf_counter()
    frame = inputs.current
    features = core.encoder.encode(frame.rgb, return_scales=False)
    at = perf_counter()
    sites = Sites()
    with patch.object(core.spatial, 'live_transform', sites, create=True):
        clean, dp, _, _ = core.spatial.forward_frame(features, None, frame.points)
    sites.check(frame.points, dp)
    gate = perf_counter()
    # The first use of GT. Only the three diagnostic alternatives consume
    # the projected labels. No altered frame is ever returned as history.
    with np.load(path, allow_pickle=False) as gt:
        labels = torch.from_numpy(gt['semantics'])
        mask = torch.from_numpy(gt['mask_camera'].astype(bool))
    ids = (mask & (labels < 18)).flatten().nonzero().flatten()
    target = labels.flatten()[ids].long()
    hits = bench.surface.quadrant_hits(frame.points, labels, mask, bench.GRID_CFG)
    q, mass, pixel, depth, _ = sites.original
    choices, report = oracle.variants(q, mass, pixel, 4224, depth, hits)
    report.update(oracle.visible_pairs(choices, pixel, depth, 4224, bench.surface.hit_pairs(*hits)))
    ready = perf_counter()
    previous = None if previous_logits is None else previous_logits.float().softmax(-1).contiguous()
    results, clean_pred = [], None
    read_seconds = 0.
    for name in oracle.MODES:
        if name == 'clean':
            logits = clean
        else:
            sites.output = choices[name]
            with patch.object(core.spatial, 'live_transform', sites, create=True):
                logits, same, _, _ = core.spatial.forward_frame(features, None, frame.points)
            if not torch.equal(dp, same):
                raise ValueError('Raw 88-bin depth changed')
        t = perf_counter()
        now = logits.float().softmax(-1).contiguous()
        pred = readout(core, inputs, now, previous, ids, check)
        if name == 'clean':
            clean_pred = pred
            if check:
                full_check(core, inputs, clean, previous_logits, ids, pred)
        results.append(matrices(target, pred, clean_pred))
        del now, pred, logits
        read_seconds += perf_counter()-t
    if sites.calls != len(oracle.MODES):
        raise ValueError('Missing or repeated lift')
    report.update(evaluated=len(target), encode_s=at-start, spatial_s=gate-at, oracle_s=ready-gate,
                  read_s=read_seconds, elapsed_s=perf_counter()-start)
    return clean, np.stack(results), report


def rows(path, records):
    with gzip.GzipFile(filename=str(path), mode='xb', mtime=0) as compressed:
        with io.TextIOWrapper(compressed, newline='') as f:
            writer = csv.writer(f, lineterminator='\n')
            writer.writerow(['seed', 'index', 'mode', 'kind'] +
                            [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
            for key, values in records.items():
                for mode, data in zip(oracle.MODES, values):
                    for kind, matrix in zip(KINDS, data):
                        writer.writerow([*key, mode, kind, *matrix.ravel()])


def confirm_past(row, past):
    if bool(row['image_valid'][0]) != (past is not None):
        raise ValueError('History crossed a scene boundary')
    if past is not None and any(not torch.equal(row[k][0], past[k][1]) for k in ('rgb', 's2e', 'K')):
        raise ValueError('Previous frame inputs differ from clean replay')


@torch.inference_mode()
def run(args):
    if torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('CPU only. Smoke tests need a separate path.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start, sources = src.now(), manifest()
    pack, test = src.dataset()
    expected = audit.read_counts(Path('experiment_reports/v150/reflect/counts.csv.gz'))
    ref = {i: expected[:, j] for j, (_, i, _, k) in enumerate(audit.IDS) if k == 0}
    args.out.mkdir(parents=True, exist_ok=False)
    logs, records, weights = [], {}, []
    frames = test.ids[:2] if args.smoke else test.ids
    for seed in (0,) if args.smoke else (0, 1):
        model, meta = src.frozen('reflect', seed)
        weights.append(meta['sha256'])
        previous_logits, past = None, None
        print(src.now(), 'begin', seed, len(frames), flush=True)
        for j, idx in enumerate(frames):
            scene = pack['scenes'][idx]
            if idx == audit.CASES[scene].start:
                previous_logits, past = None, None
            row = test.rows[idx]
            confirm_past(row, past)
            inputs = ar.adapter.prepare_inputs(test.batch([idx]), 'cpu')
            path = Path(pack['gt_paths'][idx])
            if row['token'] != path.parent.name:
                raise ValueError('Ground-truth frame mismatch')
            previous_logits, data, stats = one(model, inputs, previous_logits, path, args.smoke)
            if not np.array_equal(data[0, 0].sum(1), ref[idx][seed].sum(1)):
                raise ValueError('Ground-truth histogram mismatch vs normal validation')
            different = int(np.abs(data[0, 0]-ref[idx][seed]).sum()//2)
            logs.append(dict(seed=seed, scene=scene, index=idx, token=row['token'], gt=ar.digest(path),
                             vs_gpu_count_l1_half=different, **stats))
            records[seed, idx] = data
            past = row
            del inputs
            if args.smoke:
                print(logs[-1], flush=True)
            elif j == 0 or (j+1) % 16 == 0 or j+1 == len(frames):
                print(src.now(), seed, j+1, stats['elapsed_s'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
        del model, previous_logits, past
        rows(args.out/f'counts_{seed}.csv.gz', {k: v for k, v in records.items() if k[0] == seed})
        audit.save(args.out/f'support_{seed}.csv', [v for v in logs if v['seed'] == seed])
    info = dict(start=start, end=src.now(), argv=sys.argv, device='cpu', threads=torch.get_num_threads(),
                oracle=True, smoke=args.smoke, history='clean', horizon=0, torch=str(torch.__version__),
                numpy=np.__version__, python=sys.version, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                files=sources, models=weights, outputs={f.name: ar.digest(f) for f in sorted(args.out.iterdir())})
    with (args.out/'manifest.json').open('x') as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write('\n')
    print(info['end'], 'completed', len(records), 'frames', flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
