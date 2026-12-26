"""Compare cached feature to final label cost and diagnose pixel-to-voxel class transfer.

The projection probes run *after* timing. The oracle uses ground truth only to
count potentially repairable errors. It is never a prediction or an input.
"""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.audit_priorocc_v7 import confusion, summary


def project(indices, s2e, intrinsics, coarse, fine):
    """Choose the most frontal in-frame view, without using GT or depth labels."""
    xyz = (indices.float() + .5) * .4 + indices.new_tensor([-40., -40., -1.], dtype=torch.float)
    xyz = (xyz[None] - s2e[:, None, :3, 3]) @ s2e[:, :3, :3]
    uvz = xyz @ intrinsics.transpose(1, 2)
    z = uvz[..., 2]
    uv = (uvz[..., :2] / z.clamp_min(.01)[..., None] + .5).floor().long()
    u, v = uv.unbind(2)
    valid = (z > .1) & (u >= 0) & (v >= 0) & (u < fine.shape[-1]) & (v < fine.shape[-2])
    score = z / xyz.norm(dim=-1).clamp_min(.01)
    best, cam = score.masked_fill(~valid, -1.).max(0)
    ix = torch.arange(cam.numel(), device=cam.device)
    x = u[cam, ix].clamp(0, fine.shape[-1] - 1)
    y = v[cam, ix].clamp(0, fine.shape[-2] - 1)
    coarse_score, coarse_label = coarse.max(1)
    label = coarse_label.masked_fill(coarse_score == 0, 255)[cam, y//16, x//16]
    return label.masked_fill(best < 0, 255), fine[cam, y, x].masked_fill(best < 0, 255)


def raw_labels(record):
    views = []
    for cam in record['cams']:
        with Image.open(cam['seg_path']) as im:
            views.append(np.asarray(im.resize((704, 256), Image.NEAREST), dtype=np.uint8))
    return torch.from_numpy(np.stack(views))


def timed(model, inputs, sparse):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    pred, _, _, state = model.forward_frame(*inputs, labels_only=sparse)
    if not sparse:
        pred = pred.argmax(-1).byte()
    torch.cuda.synchronize()
    return pred, state, (time.perf_counter_ns() - start) / 1e6, torch.cuda.max_memory_allocated() / 2**20


@torch.inference_mode()
def probe(model, data, records, writer, key, repetition):
    pack, _, ids, labels, masks = data
    history = None
    sums, times = {}, []
    for j, i in enumerate(ids):
        if not (j and ids[j-1] == i-1 and pack['scenes'][i-1] == pack['scenes'][i] and pack['has_prev'][i]):
            history = None
        pose = pack['prev2cur'][i] if history is not None else None
        seg = pack['segs'][i].float().cuda()
        inputs = (pack['feats'][i].cuda(), seg,
                  bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda'), history, pose)
        # Alternate call order. Retain only CPU copies of outputs between calls.
        results = {}
        for sparse in ((True, False) if (j + repetition) % 2 else (False, True)):
            pred, state, ms, peak = timed(model, inputs, sparse)
            results[sparse] = (pred[0].cpu().numpy(), state.cpu(), ms, peak)
            del pred, state
        dense, history_cpu, ms0, peak0 = results[False]
        fast, _, ms1, peak1 = results[True]
        history = history_cpu.cuda()
        del inputs
        gt, mask = labels[i].numpy(), masks[i].numpy()
        preds = {'dense': dense, 'sparse': fast}
        if records is not None:
            xyz = torch.from_numpy(np.argwhere(dense != 17)).cuda()
            choices = project(xyz, pack['s2e'][i].cuda(), pack['K'][i].cuda(), seg, records[i].cuda())
            for tag, query in zip(('coarse', 'fine'), choices):
                rgb = dense.copy()
                vals = query.cpu().numpy()
                apply = vals < 17
                rgb[tuple(xyz.cpu().numpy()[apply].T)] = vals[apply]
                preds[tag] = rgb
                preds['oracle_' + tag] = np.where(rgb == gt, rgb, dense)
            del xyz, choices, query
        for tag, p in preds.items():
            sums[tag] = sums.get(tag, 0) + confusion(gt[mask], p[mask])
        changed = int((dense != fast).sum())
        times.append((ms0, ms1, peak0, peak1, changed))
        writer.writerow([key, repetition, i, pack['scenes'][i], ms0, ms1, peak0, peak1, changed])
    stats = np.asarray(times)
    print(key, repetition, 'median', np.median(stats[5:, :2], axis=0),
          'peak', stats[:, 2:4].max(0), 'changed', int(stats[:, 4].sum()), flush=True)
    return sums


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = bench.load_mini(args.cache)
    pack = data[0]
    records = None
    if args.pixel_probe:
        if args.cache != bench.CACHE_FILE:
            raise ValueError('Use original priors for the comparison to their PNG source')
        source_records = source.build_index()
        if [r['gt_path'] for r in source_records] != pack['gt_paths']:
            raise ValueError('Unexpected record order')
        records = {i: raw_labels(source_records[i]) for i in data[2]}
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'labels.csv').open('x', newline='') as f, (args.out/'summary.csv').open('x', newline='') as g:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['checkpoint', 'repeat', 'frame', 'scene', 'dense_ms', 'sparse_ms',
                         'dense_mib', 'sparse_mib', 'changed'])
        agg = None
        for path in args.checkpoints:
            bench.verify_fold(path)
            variant = path.stem.rsplit('_', 1)[0]
            model = bench.RealV7BenchModel(variant, pack['depth_w'], pack['depth_b'])
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            model.cuda().eval()
            for r in range(2):
                cms = probe(model, data, records if r == 0 else None, writer, path.stem, r)
                for name, cm in cms.items():
                    row = dict(checkpoint=path.stem, repeat=r, readout=name, **summary(cm))
                    if agg is None:
                        agg = csv.DictWriter(g, fieldnames=list(row), lineterminator='\n')
                        agg.writeheader()
                    agg.writerow(row)
                    if not r:
                        print(name, 'mIoU', round(row['miou'], 4), 'fixed17', round(row['miou17'], 4))
                np.savez_compressed(args.out/f'{path.stem}_{r}.npz', **cms)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    parser.add_argument('--pixel-probe', action='store_true')
    run(parser.parse_args())
