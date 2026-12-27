"""Offline, CPU-only check of bytes, decoded RGB and training support.

The content manifest describes a dataset release, not a model input. Validation
labels are inspected here only, never handed to a model. Each frame is decoded
once. Retained data consists of fingerprints and per-scene summary counters.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import windows_v173 as windows
from tools.eval.audit_windows_v173 import save
from tools.eval.tables_v173 import check


class Duplicates:
    """Fingerprint repetitions. Keep at most a few examples per family and split."""
    def __init__(self):
        self.first = {}
        self.counts = Counter()
        self.example = {}

    def add(self, kind, fingerprint, split, token, camera=''):
        key = (kind, fingerprint)
        item = (split, token, camera)
        same = self.first.setdefault(key, item)
        if same == item:
            return
        category = ('across_splits' if same[0] != split else 'within_'+split)+'_'+kind
        self.counts[category] += 1
        if self.counts[category] <= 5:
            self.example.setdefault(category, []).append([same, item])


def signature(parts):
    h = sha256()
    for part in parts:
        h.update(part)
    return h.digest()


def check_jpeg(data, size):
    """Match the student's PIL decode, dimensions and byte conversion."""
    with Image.open(BytesIO(data)) as im:
        check(im.format == 'JPEG' and im.size[::-1] == tuple(size), 'JPEG dimensions or format')
        out = im.convert('RGB').resize((windows.window['IMG_W'], windows.window['IMG_H']),
                                       Image.BILINEAR)
        return sha256(out.tobytes()).digest()


def check_depth(data, ds, t):
    check(len(data) > 0 and len(data) % 20 == 0, 'Malformed XYZIR')
    cloud = np.frombuffer(data, dtype=np.float32).reshape(-1, 5)[:, :3]
    check(np.isfinite(cloud).all(), 'Nonfinite XYZ')
    projected = windows.adapter['project_depth'](cloud, ds._lidar_pose[t], ds._s2e[t],
                                                ds._raw_k[t], ds._size[t])
    check(projected.shape == (6, 16, 44) and np.isfinite(projected).all()
          and ((projected == 0) | ((projected >= 1.) & (projected < 45.))).all(),
          'Unexpected projected depths')
    return int(np.count_nonzero(projected)), sha256(projected).digest()


def target_use(ds):
    used = np.zeros(len(ds.infos), np.int32)
    if ds.training:
        for t in ds.indices:
            check(t+4 < len(ds.infos) and ds.infos[t]['scene_token'] == ds.infos[t+4]['scene_token'],
                  'Temporal objective crosses a scene boundary')
            used[t:t+5] += 1
    return used


def scan(ds, duplicates, samples, *, progress=1000):
    """Only the raw frames in a training window's t..t+4 need enough visible sites."""
    check(samples >= 1, 'Nonpositive temporal sample count')
    used = target_use(ds)
    classes = np.zeros(18, np.int64)
    counters, sizes = Counter(), Counter()
    checkpoints = []
    source, decoded = sha256(), sha256()
    enabled = []
    for t, row in enumerate(ds.infos):
        name, token = row['scene_name'], row['token']
        if not checkpoints or checkpoints[-1]['scene'] != name:
            scene_source, scene_decoded = sha256(), sha256()
            checkpoints.append(dict(split=ds.split, scene=name, frames=0, training_targets=0,
                                    projected_frames=0, min_visible=None, min_training_visible=None,
                                    min_projected=None, empty_depth=0))
        stats = checkpoints[-1]
        stats['frames'] += 1
        before, after = sha256(), sha256()

        def read(path, kind):
            p = Path(path)
            data = p.read_bytes()
            value = sha256(data).digest()
            counters[kind] += 1
            sizes[kind] += len(data)
            before.update(p.relative_to(ds.root).as_posix().encode()+b'\0'+value)
            return data, value

        try:
            hashes = []
            for j, camera in enumerate(windows.CAMERAS):
                data, file_key = read(ds._images[t][j], 'rgb')
                image_key = check_jpeg(data, ds._size[t, j])
                duplicates.add('jpeg', file_key, ds.split, token, camera)
                duplicates.add('rgb', image_key, ds.split, token, camera)
                hashes.append(image_key)
            views = signature(hashes)
            duplicates.add('six_views', views, ds.split, token)
            after.update(views)
            data, file_key = read(Path(row['occ_path'])/'labels.npz', 'labels')
            gt, mask = windows.read_target(BytesIO(data))
            visible = gt[mask]
            classes += np.bincount(visible, minlength=18)
            target_key = signature((np.ascontiguousarray(mask), visible))
            duplicates.add('npz', file_key, ds.split, token)
            duplicates.add('visible_target', target_key, ds.split, token)
            after.update(target_key)
            stats['min_visible'] = min(stats['min_visible'] or visible.size, visible.size)
            if used[t]:
                check(visible.size >= samples,
                      f'{visible.size} visible sites, need {samples} in {used[t]} windows')
                stats['training_targets'] += 1
                enabled.append(visible.size)
                stats['min_training_visible'] = min(stats['min_training_visible'] or visible.size,
                                                     visible.size)
            if ds.training and row['forecast'] is not None:
                data, file_key = read(ds._lidar[t], 'lidar')
                occupied, depth_key = check_depth(data, ds, t)
                duplicates.add('lidar', file_key, ds.split, token)
                stats['projected_frames'] += 1
                stats['empty_depth'] += int(occupied == 0)
                current = stats['min_projected']
                stats['min_projected'] = occupied if current is None else min(current, occupied)
                after.update(depth_key)
        except Exception as exc:
            raise ValueError(f'{ds.split}/{name}/{token} {exc}') from exc

        key = token.encode()+b'\0'
        for accumulator in (scene_source, source):
            accumulator.update(key+before.digest())
        for accumulator in (scene_decoded, decoded):
            accumulator.update(key+after.digest())
        stats['source_sha256'], stats['decoded_sha256'] = scene_source.hexdigest(), scene_decoded.hexdigest()
        if progress and (t+1) % progress == 0:
            print(ds.split, t+1, 'of', len(ds.infos), flush=True)

    check(counters == ds.file_count and sizes == ds.file_bytes, 'File totals changed during scan')
    expected = len(ds.indices) if ds.training else 0
    check(counters['lidar'] == expected and used.sum() == 5*expected, 'Training coverage mismatch')
    check(len(checkpoints) == len(ds.ordered_scenes), 'Scene count mismatch')
    report = dict(identity=ds.identity, source_sha256=source.hexdigest(),
                  decoded_sha256=decoded.hexdigest(), files=dict(counters),
                  bytes=dict(sizes), frames=len(ds.infos),
                  training_target_frames=len(enabled), temporal_masks=int(used.sum()),
                  minimum_visible=min(s['min_visible'] for s in checkpoints))
    if ds.training:
        check(enabled, 'No legal training targets')
        report.update(minimum_training_visible=min(enabled),
                      minimum_projected=min(s['min_projected'] for s in checkpoints
                                            if s['min_projected'] is not None),
                      empty_depth=sum(s['empty_depth'] for s in checkpoints),
                      train_visible=classes.tolist(), weights=windows.weights(classes).tolist())
    return report, checkpoints


def compare(observed, expected):
    for key in ('schema', 'version', 'samples'):
        check(observed[key] == expected[key], 'Release setting changed '+key)
    for split in ('train','val'):
        for key in ('identity', 'source_sha256', 'decoded_sha256'):
            check(observed[split][key] == expected[split][key], f'{split} release changed {key}')


def run(args):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use a CPU process')
    check(not args.out.exists(), 'Choose a fresh output directory')
    windows.worker_init(0)
    start = perf_counter()
    train, val = windows.build_datasets(args.root, args.version)
    duplicates, scenes = Duplicates(), []
    report = dict(schema=1, version=args.version, samples=args.samples,
                  index_wall_seconds=perf_counter()-start, pillow=PILLOW_VERSION,
                  numpy=np.__version__, torch=str(torch.__version__))
    for ds in (train,val):
        then = perf_counter()
        stats, rows = scan(ds, duplicates, args.samples)
        stats['wall_seconds'] = perf_counter()-then
        report[ds.split] = stats
        scenes.extend(rows)
        print(ds.split, stats, flush=True)
    cross = any(key.startswith('across_splits_') for key in duplicates.counts)
    report.update(repetitions=dict(duplicates.counts), examples=duplicates.example,
                  common_logs=len(train.shared_logs), cross_split_exact_match=cross,
                  seconds=perf_counter()-start,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    check(not torch.cuda.is_initialized(), 'Unexpected GPU initialization')
    if args.compare:
        compare(report, json.loads(args.compare.read_text()))
        report['matched_release'] = True
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/'scenes.csv', scenes)
    (args.out/'content.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Repeated content', report['repetitions'], flush=True)
    if cross:
        print('Review the exact cross-split matches in content.json before interpreting scores.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--version', default='v1.0-trainval', choices=('v1.0-trainval','v1.0-mini'))
    parser.add_argument('--samples', type=int, default=4096)
    parser.add_argument('--compare', type=Path, help='Expected content.json, including the protocol')
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v173_content'))
    run(parser.parse_args())
