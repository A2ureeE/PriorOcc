#!/usr/bin/env python
"""Build nuScenes forecasts from BEVDet train/val info files.

At 2 Hz the input is [-1, -0.5, 0] s. Future keyframes +1/+2/+3/+4
give +0.5/+1/+1.5/+2 s. Save these to *_forecast_2s.pkl. Use --legacy
only for archived runs expecting *_forecast.pkl and +1/+2/+3 s.
Keep rejected frames so a valid anchor can still look up its history.
"""

import os
import argparse
import pickle

FUTURE_OFFSETS = (1, 2, 3, 4)
LEGACY_OFFSETS = (2, 4, 6)
HISTORY_OFFSETS = [2, 1]
HORIZONS_SEC = [offset / 2 for offset in FUTURE_OFFSETS]
TIMESTAMP_TOL_SEC = 0.3


def resolve_occ_path(occ_path, root_path):
    """Resolve occ_path to an existing directory containing labels.npz.

    Try the path as-is first. If labels.npz is not found, attempt to
    remap a leading 'data/nuscenes/' prefix to root_path.
    """
    labels_path = os.path.join(occ_path, 'labels.npz')
    if os.path.exists(labels_path):
        return occ_path

    for prefix in ['./data/nuscenes/', 'data/nuscenes/']:
        if occ_path.startswith(prefix):
            remapped = os.path.join(root_path, occ_path[len(prefix):])
            if os.path.exists(os.path.join(remapped, 'labels.npz')):
                return remapped
            break

    return None


def build_forecast(infos, anchor_idx, root_path, stats, offsets=FUTURE_OFFSETS):
    """Build forecast dict for a single anchor frame.

    Args:
        infos: Sorted list of info dicts (by timestamp).
        anchor_idx: Index of the anchor (current) frame.
        root_path: Data root path for occ_path remapping.
        stats: Dict for accumulating rejection statistics.
        offsets: Positive keyframe offsets on the 2 Hz timeline.

    Returns:
        forecast dict if valid, None if invalid.
    """
    anchor_info = infos[anchor_idx]
    anchor_scene = anchor_info['scene_token']
    anchor_ts = anchor_info['timestamp']

    history_indices = []
    history_tokens = []
    for offset in HISTORY_OFFSETS:
        h_idx = anchor_idx - offset
        if h_idx < 0:
            stats['no_history'] += 1
            return None
        h_info = infos[h_idx]
        if h_info['scene_token'] != anchor_scene:
            stats['no_history'] += 1
            return None
        if offsets != LEGACY_OFFSETS:
            age = (anchor_ts - h_info['timestamp']) / 1e6
            if abs(age - offset / 2) > TIMESTAMP_TOL_SEC:
                stats['ts_mismatch'] += 1
                return None
        history_indices.append(h_idx)
        history_tokens.append(h_info['token'])

    history_indices.append(anchor_idx)
    history_tokens.append(anchor_info['token'])

    future_indices = []
    future_tokens = []
    future_occ_paths = []

    for offset in offsets:
        f_idx = anchor_idx + offset
        if f_idx >= len(infos):
            stats['cross_scene'] += 1
            return None

        f_info = infos[f_idx]

        if f_info['scene_token'] != anchor_scene:
            stats['cross_scene'] += 1
            return None

        dt_sec = (f_info['timestamp'] - anchor_ts) / 1e6
        if abs(dt_sec - offset / 2) > TIMESTAMP_TOL_SEC:
            stats['ts_mismatch'] += 1
            return None

        occ_path = resolve_occ_path(f_info['occ_path'], root_path)
        if occ_path is None:
            stats['missing_occ'] += 1
            return None

        future_indices.append(f_idx)
        future_tokens.append(f_info['token'])
        future_occ_paths.append(occ_path)

    return {
        'history_indices': history_indices,
        'history_tokens': history_tokens,
        'future_indices': future_indices,
        'future_tokens': future_tokens,
        'horizons_sec': [offset / 2 for offset in offsets],
        'future_occ_paths': future_occ_paths,
    }


def verify_forecast_pkl(forecast_pkl, offsets=FUTURE_OFFSETS):
    """Verify a forecast pkl: check all forecast dicts are internally consistent."""
    with open(forecast_pkl, 'rb') as f:
        dataset = pickle.load(f)
    infos = dataset['infos']

    valid = 0
    for idx, info in enumerate(infos):
        fc = info.get('forecast', None)
        if fc is None:
            continue
        valid += 1

        assert fc['horizons_sec'] == [o / 2 for o in offsets], idx
        assert fc['history_indices'] == [idx - 2, idx - 1, idx], idx
        assert fc['future_indices'] == [idx + o for o in offsets], idx
        for side in ('history', 'future'):
            indices = fc[side + '_indices']
            assert len(indices) == len(fc[side + '_tokens']), idx
            for pos, token in zip(indices, fc[side + '_tokens']):
                assert 0 <= pos < len(infos), idx
                frame = infos[pos]
                assert frame['scene_token'] == info['scene_token'], idx
                assert frame['token'] == token, idx
                if side == 'future' or offsets != LEGACY_OFFSETS:
                    dt = (frame['timestamp'] - info['timestamp']) / 1e6
                    assert abs(dt - (pos - idx) / 2) <= TIMESTAMP_TOL_SEC, idx
        assert len(fc['future_occ_paths']) == len(offsets), idx
        for pos, folder in zip(fc['future_indices'], fc['future_occ_paths']):
            expected = resolve_occ_path(infos[pos]['occ_path'], os.path.dirname(forecast_pkl))
            assert expected and os.path.samefile(folder, expected), idx

    print(f'  {os.path.basename(forecast_pkl)}: '
          f'{valid} valid / {len(infos)} total anchors')


def create_forecast_infos(root_path, extra_tag, version,
                           max_samples=None, verify_only=False, legacy=False):
    """Create forecast info pkl files from existing BEVDet info pkls."""
    dataroot = root_path if root_path.endswith('/') else root_path + '/'

    offsets = LEGACY_OFFSETS if legacy else FUTURE_OFFSETS
    suffix = '_forecast.pkl' if legacy else '_forecast_2s.pkl'
    if verify_only:
        for split in ['train', 'val']:
            forecast_pkl = os.path.join(
                dataroot, f'{extra_tag}_infos_{split}{suffix}')
            if os.path.exists(forecast_pkl):
                verify_forecast_pkl(forecast_pkl, offsets)
            else:
                print(f'Skipping {split}: {forecast_pkl} not found')
        return

    for split in ['train', 'val']:
        input_pkl = os.path.join(dataroot, f'{extra_tag}_infos_{split}.pkl')
        output_pkl = os.path.join(
            dataroot, f'{extra_tag}_infos_{split}{suffix}')

        if not os.path.exists(input_pkl):
            print(f'Skipping {split}: {input_pkl} not found')
            continue

        print(f'\nProcessing {split}: {input_pkl}')
        with open(input_pkl, 'rb') as f:
            dataset = pickle.load(f)

        infos = sorted(dataset['infos'], key=lambda e: e['timestamp'])
        dataset['infos'] = infos

        stats = {
            'total': len(infos), 'valid': 0, 'invalid': 0,
            'no_history': 0, 'cross_scene': 0,
            'ts_mismatch': 0, 'missing_occ': 0,
        }

        valid_count = 0
        for idx, info in enumerate(infos):
            forecast = build_forecast(infos, idx, root_path, stats, offsets)
            if forecast is not None:
                valid_count += 1
                if max_samples is not None and valid_count > max_samples:
                    info['forecast'] = None
                    stats['invalid'] += 1
                    continue
                info['forecast'] = forecast
                stats['valid'] += 1
            else:
                info['forecast'] = None
                stats['invalid'] += 1

        print(f'  total={stats["total"]}, valid={stats["valid"]}, '
              f'invalid={stats["invalid"]}')
        print(f'  reasons: no_history={stats["no_history"]}, '
              f'cross_scene={stats["cross_scene"]}, '
              f'ts_mismatch={stats["ts_mismatch"]}, '
              f'missing_occ={stats["missing_occ"]}')

        if not legacy:
            dataset.setdefault('metadata', {})['forecast_valid_total'] = valid_count
        with open(output_pkl, 'wb') as f:
            pickle.dump(dataset, f)
        print(f'  Saved: {output_pkl}')

    print('\n--- Verification ---')
    for split in ['train', 'val']:
        forecast_pkl = os.path.join(
            dataroot, f'{extra_tag}_infos_{split}{suffix}')
        if os.path.exists(forecast_pkl):
            verify_forecast_pkl(forecast_pkl, offsets)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Create 4D forecast info pkl files')
    parser.add_argument('--root-path', type=str, default='data/nuscenes',
                        help='Path to nuScenes dataset root')
    parser.add_argument('--extra-tag', type=str, default='bevdetv2-nuscenes',
                        help='Prefix for info filenames')
    parser.add_argument('--version', type=str, default='v1.0-trainval',
                        choices=['v1.0-trainval', 'v1.0-mini', 'v1.0-test'],
                        help='nuScenes dataset version')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Limit valid forecast anchors for debugging')
    parser.add_argument('--verify-only', action='store_true',
                        help='Only verify the selected metadata without writing')
    parser.add_argument('--legacy', action='store_true',
                        help='Select archived 1/2/3 s horizons and filenames')
    args = parser.parse_args()

    create_forecast_infos(
        root_path=args.root_path,
        extra_tag=args.extra_tag,
        version=args.version,
        max_samples=args.max_samples,
        verify_only=args.verify_only, legacy=args.legacy,
    )
