"""Offline content checks use independent synthetic train and validation scenes."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from tools.eval import content_v173 as content, windows_v173 as windows

fake_tables = runpy.run_path(str(Path(__file__).with_name('test_windows_v173.py')))['fake_tables']


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(windows.raw, 'sdk_partitions',
                        lambda version: windows.raw.Split({'tinyA'}, {'tinyB'}))
    fake_tables(tmp_path, with_files=True)
    for t in range(2, 8):
        path = tmp_path/'gts'/'tinyA'/f'f0_{t}'/'labels.npz'
        gt = np.zeros(windows.SHAPE, dtype=np.uint8, order='F')
        gt[0, 0, 0] = t
        mask = np.zeros_like(gt, dtype=bool)
        mask[0, 0, :2] = True
        np.savez_compressed(path, mask_camera=mask, semantics=gt)
    return tmp_path


def test_boundaries_count_only_when_used_and_visible_mins_are_real(raw):
    train, val = windows.build_datasets(raw)
    duplicates = content.Duplicates()
    stats, rows = content.scan(train, duplicates, 2)
    assert content.target_use(train).tolist() == [0,0,1,2,2,2,2,1]
    assert stats['temporal_masks'] == 10 and stats['training_target_frames'] == 6
    assert stats['minimum_visible'] == 1 and stats['minimum_training_visible'] == 2
    assert stats['weights'] == train.weights.tolist()
    assert stats['minimum_projected'] == 6 and stats['empty_depth'] == 0
    assert rows[0]['projected_frames'] == 2
    val_stats, rows = content.scan(val, duplicates, 4096)
    assert val_stats['minimum_visible'] == 1 and val_stats['temporal_masks'] == 0
    assert 'weights' not in val_stats and 'minimum_training_visible' not in val_stats
    assert rows[0]['projected_frames'] == 0
    json.dumps((stats, val_stats, rows), allow_nan=False)
    with pytest.raises(ValueError, match='f0_2.*need 3'):
        content.scan(train, content.Duplicates(), 3)


def test_exact_cross_split_bytes_and_decoder_matches_use_content_not_paths(raw):
    for c in windows.CAMERAS:
        directory = raw/'samples'/c
        source, dest = directory/f'f0_2_{c}.jpg', directory/f'f1_0_{c}.jpg'
        dest.write_bytes(source.read_bytes())
    train, val = windows.build_datasets(raw)
    duplicate = content.Duplicates()
    content.scan(train, duplicate, 2)
    content.scan(val, duplicate, 2)
    assert duplicate.counts['across_splits_six_views'] > 0
    assert duplicate.counts['across_splits_jpeg'] >= 6
    assert duplicate.counts['across_splits_rgb'] >= 6
    assert duplicate.counts['across_splits_visible_target'] == 0


def test_release_digest_changes_if_copied_bytes_differ_despite_identical_decoding(raw):
    def release():
        report = dict(schema=1, version='v1.0-trainval', samples=2)
        for ds in windows.build_datasets(raw):
            report[ds.split] = content.scan(ds, content.Duplicates(), 2)[0]
        return report

    before = release()
    content.compare(before, deepcopy(before))
    camera = windows.CAMERAS[0]
    path = raw/'samples'/camera/f'f0_3_{camera}.jpg'
    path.write_bytes(path.read_bytes()+b'changed')
    after = release()
    assert before['train']['identity'] == after['train']['identity']
    assert before['train']['decoded_sha256'] == after['train']['decoded_sha256']
    assert before['val'] == after['val']
    with pytest.raises(ValueError, match='source_sha256'):
        content.compare(after, before)
    after['train']['source_sha256'] = before['train']['source_sha256']
    after['train']['decoded_sha256'] = ''
    with pytest.raises(ValueError, match='decoded_sha256'):
        content.compare(after, before)


def test_command_checks_a_relocated_copy_and_rejects_changed_bytes(raw, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1')
    monkeypatch.setattr(windows, 'worker_init', lambda _: None)
    args = SimpleNamespace(version='v1.0-trainval', root=raw, samples=2, compare=None,
                           out=raw/'source')
    content.run(args)
    args.compare = args.out/'content.json'
    args.root = raw/'other'
    import shutil
    for sub in ('v1.0-trainval', 'samples', 'gts'):
        shutil.copytree(raw/sub, args.root/sub)
    args.out = raw/'match'
    content.run(args)
    assert json.loads((args.out/'content.json').read_text())['matched_release']
    camera = windows.CAMERAS[-1]
    path = args.root/'samples'/camera/f'f1_2_{camera}.jpg'
    path.write_bytes(path.read_bytes()+b'changed')
    args.out = raw/'mismatch'
    with pytest.raises(ValueError, match='val release changed source_sha256'):
        content.run(args)
    assert not args.out.exists()


@pytest.mark.parametrize('broken', ['valid_bytes_invalid_jpeg', 'wrong_size', 'xyz_nan', 'too_few'])
def test_failure_identifies_the_training_scene_and_token(raw, broken):
    camera = windows.CAMERAS[0]
    path = raw/'samples'/camera/f'f0_2_{camera}.jpg'
    if broken == 'valid_bytes_invalid_jpeg':
        path.write_bytes(b'1234')
    if broken == 'wrong_size':
        content.Image.new('RGB', (8,8)).save(path)
    if broken == 'xyz_nan':
        np.array([np.nan, 1., 1., 2., 0.], np.float32).tofile(
            raw/'samples'/'LIDAR_TOP'/'f0_2_LIDAR_TOP.pcd.bin')
    if broken == 'too_few':
        target = raw/'gts'/'tinyA'/'f0_2'/'labels.npz'
        gt = np.zeros(windows.SHAPE, dtype=np.uint8)
        mask = np.zeros_like(gt, dtype=bool)
        mask[0,0,0] = True
        np.savez_compressed(target, semantics=gt, mask_camera=mask)
    train, _ = windows.build_datasets(raw)
    with pytest.raises(ValueError, match='train/tinyA/f0_2'):
        content.scan(train, content.Duplicates(), 2)
