"""Inventory, resource estimates and optional byte-for-byte reference checks.

Use the raw nuScenes directory, independently of any model checkpoint.
Reference shards are read sequentially. Nothing is exported except small
text manifests and summary statistics. One process, one CPU thread.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.windows_v173 import build_datasets, raw, adapter, check


def file_hash(path):
    value = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def save(path, rows):
    it = iter(rows)
    first = next(it)
    with path.open('x', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(first), lineterminator='\n')
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(it)


def records(dataset):
    reverse = {j: i for i, j in enumerate(dataset.indices)}
    for t, frame in enumerate(dataset.infos):
        fc = frame['forecast']
        yield dict(scene=frame['scene_name'], log=frame['log_token'], token=frame['token'],
                   frame=t, sample=reverse.get(t, ''), prev=frame['prev'], next=frame['next'],
                   sample_us=frame['timestamp'], lidar_us=frame['lidar_timestamp'],
                   eligible=int(fc is not None),
                   history='|'.join(fc['history_tokens']) if fc else '',
                   future='|'.join(fc['future_tokens']) if fc else '')


def budget(train_frames, train_windows, val_frames, val_windows, *, batch=4, workers=2, prefetch=2):
    """Payload bytes exclude Python metadata, allocator slack and file headers."""
    check(0 < train_windows <= train_frames and 0 < val_windows <= val_frames
          and batch > 0 and workers >= 0 and prefetch > 0, 'Invalid budget')
    voxel = 200*200*16
    rgb = 2*6*256*704*3
    inputs = rgb + 2*6*(9+16)*4 + 2*16*4 + 2*8 + 2
    supervised = inputs + 5*voxel*2
    lidar = 6*16*44*4
    batches = math.ceil(train_windows/batch)
    return dict(train_frames=train_frames, train_windows=train_windows,
                val_frames=val_frames, val_windows=val_windows, batch=batch,
                batches_per_epoch=batches, final_batch=1+(train_windows-1) % batch,
                train_jpeg_reads_per_epoch=train_windows*12,
                train_npz_reads_per_epoch=train_windows*5,
                train_lidar_reads_per_epoch=train_windows,
                val_predictions_collected_bytes=val_frames*5*voxel,
                val_predictions_stream_bytes=5*voxel,
                val_confusion_accumulator_bytes=5*18*18*8,
                train_supervised_batch_bytes=supervised*batch,
                train_input_batch_bytes=inputs*batch,
                prefetch_payload_bytes=workers*prefetch*supervised*batch,
                train_expanded_archive_bytes=train_windows*(supervised+lidar),
                val_expanded_archive_bytes=val_frames*inputs,
                archive_free_inference_bytes_per_frame=inputs,
                one_rgb_six_view_frame_bytes=rgb//2,
                training_depth_bytes_per_window=lidar)


def describe(ds):
    count = Counter(r['scene_name'] for r in ds.infos)
    windows = Counter(r['scene_name'] for r in ds.infos if r['forecast'] is not None)
    check(not set(count)-set(windows), 'At least one scene has no usable anchor')
    stats = dict(split=ds.split, frames=len(ds.infos), windows=sum(windows.values()),
                 samples=len(ds), scenes=len(count), unique_logs=len({r['log_token'] for r in ds.infos}),
                 shared_drive_logs=len(ds.shared_logs), identity=ds.identity,
                 global_timestamp_interleavings=ds.global_interleavings,
                 timestamp_rejections=sum(max(0, n-6)-windows[k] for k, n in count.items()),
                 files=dict(ds.file_count), bytes=dict(ds.file_bytes))
    return stats


def same(got, expected):
    check(set(got) == set(expected), 'Unexpected sample field')
    for key in got:
        a, b = got[key], expected[key]
        if isinstance(a, torch.Tensor):
            check(a.dtype == b.dtype and torch.equal(a, b), 'Tensor mismatch '+key)
        elif key == 'lidar_path':
            # The two copies may be mounted at different locations.
            check([Path(v).parts[-3:] for v in a] == [Path(v).parts[-3:] for v in b],
                  'LiDAR path mismatch')
        else:
            check(a == b, 'Field mismatch '+key)


def compare(train, val, manifest, folder):
    reference = json.loads(manifest.read_text())
    check(reference.get('archive') == 'RGB windows v2' and reference['train'] == len(train)
          and reference['test'] == len(val) and set(reference['fields']) == adapter['INPUT_KEYS'],
          'Nonmatching reference archive')
    np.testing.assert_array_equal(train.weights.numpy(), np.asarray(reference['weights'], np.float32))
    rows = []
    for phase, ds in (('train', train), ('test', val)):
        cursor = 0
        for item in reference['shards']:
            if item['phase'] != phase:
                continue
            n = item['n']
            check(0 < n <= 8 and item['start'] == cursor and
                  item['name'] == f'{phase}_{cursor:03d}.pt', 'Unexpected shard range')
            path = folder/item['name']
            check(path.stat().st_size == item['bytes'] and file_hash(path) == item['sha256'],
                  'Changed shard '+str(path))
            archive = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            expected_tokens = list(ds.tokens[cursor:cursor+n])
            check(archive['token'] == expected_tokens and
                  sha256('|'.join(expected_tokens).encode()).hexdigest() == item['tokens_sha256'],
                  'Reference ordering mismatch')
            # Limit the live image and target allocations to a single four-window batch.
            for offset in range(0, n, 4):
                size = min(4, n-offset)
                start = cursor+offset
                expected = {k: v[6*offset:6*(offset+size)] if k == 'lidar_depth'
                            else v[offset:offset+size] for k, v in archive.items()}
                tick = perf_counter()
                with ExitStack() as stack:
                    if not ds.training:
                        denied = AssertionError('Validation input opened supervision')
                        for source in ('numpy.load', 'numpy.fromfile'):
                            stack.enter_context(patch(source, side_effect=denied))
                    got = ds.batch(range(start, start+size))
                decoded = perf_counter()
                if ds.training:
                    got['lidar_depth'] = adapter['prepare_targets'](got, ds, 'cpu').lidar_depth
                depth = perf_counter()
                same(got, expected)
                rows.append(dict(phase=phase, start=start, n=size, shard=item['name'],
                                 input_s=decoded-tick, projection_s=depth-decoded,
                                 tensor_bytes=sum(v.numel()*v.element_size() for v in got.values()
                                                  if isinstance(v, torch.Tensor))))
                del got, expected
            cursor += n
            del archive
            if cursor % 40 == 0 or cursor == len(ds):
                print('Verified', phase, cursor, 'of', len(ds), flush=True)
        check(cursor == len(ds), 'Truncated archive')
    return rows


def run(args):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use a CPU process')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    check(not args.out.exists(), 'Choose a fresh output directory')
    check((args.compare_manifest is None) == (args.compare_folder is None),
          'Need both --compare-manifest and --compare-folder')
    start = perf_counter()
    train, val = build_datasets(args.root, args.version)
    train_info, val_info = describe(train), describe(val)
    index_time = perf_counter()-start
    observed = budget(len(train.infos), len(train), len(val), val_info['windows'])
    report = dict(version=args.version, train=train_info, val=val_info, observed_budget=observed,
                  input_tables=train.metadata_hashes, file_check='unique inode and nonempty payload',
                  index_seconds=index_time, externally_supplied_prior=False)
    print(train_info, val_info, flush=True)
    if args.plan_train_frames or args.plan_val_frames:
        split = raw.sdk_partitions('v1.0-trainval')
        nt, nv = args.plan_train_frames, args.plan_val_frames
        report['conditional_plan'] = dict(
            assumption='official SDK splits, all scenes >=7 frames, all 3+4 interior clocks valid',
            train_scenes=len(split.train), val_scenes=len(split.val),
            **budget(nt, nt-6*len(split.train), nv, nv-6*len(split.val)))
    if args.check_weights or args.compare_manifest:
        tick = perf_counter()
        report.update(training_weights=train.weights.tolist(), train_visible=train.class_counts.tolist(),
                      weight_seconds=perf_counter()-tick)
    comparisons = None
    if args.compare_manifest:
        comparisons = compare(train, val, args.compare_manifest, args.compare_folder)
        report['reference_manifest'] = file_hash(args.compare_manifest)
        report['comparison'] = {}
        for phase, expected in (('train', observed['train_expanded_archive_bytes']),
                                ('test', observed['val_expanded_archive_bytes'])):
            selected = [r for r in comparisons if r['phase'] == phase]
            check(sum(r['tensor_bytes'] for r in selected) == expected, 'Payload size drift')
            report['comparison'][phase] = {key: sum(r[key] for r in selected)
                                          for key in ('n', 'tensor_bytes', 'input_s', 'projection_s')}
    check(not torch.cuda.is_initialized(), 'Unexpected GPU initialization')
    report.update(seconds=perf_counter()-start,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    args.out.mkdir(exist_ok=False, parents=True)
    for ds in (train, val):
        save(args.out/(ds.split+'.csv'), records(ds))
    if comparisons:
        save(args.out/'comparison.csv', comparisons)
    (args.out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Saved', args.out, report.get('comparison'), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, required=True)
    cli.add_argument('--version', default='v1.0-trainval')
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v173_index'))
    cli.add_argument('--check-weights', action='store_true')
    cli.add_argument('--compare-manifest', type=Path)
    cli.add_argument('--compare-folder', type=Path)
    cli.add_argument('--plan-train-frames', type=int, default=0)
    cli.add_argument('--plan-val-frames', type=int, default=0)
    run(cli.parse_args())
