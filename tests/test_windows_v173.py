"""Tiny raw sensor tables exercising the full-data path without a mini dependency."""
import hashlib
import json
import os
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest
import torch

from tools.eval import tables_v173 as raw, windows_v173 as window, audit_windows_v173 as audit


@pytest.mark.parametrize('chunk', [1, 2, 7, 32, 65536])
def test_incremental_reader_handles_json_boundaries_and_hashes(tmp_path, chunk):
    rows = [dict(a='x}☃,[]', b=[dict(k=2.5)]), {'escaped': 'a"\rb'}]
    path = tmp_path/'observed.json'
    payload = json.dumps(rows, ensure_ascii=False, indent=2).replace('\n', '\r\n').encode()
    path.write_bytes(payload)
    hashes = {}
    assert list(raw.stream(path, hashes, chunk)) == rows
    assert hashes[path.name] == hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize('body', ['', '{}', '[', '[1]', '[{},]', '[{}{}]', '[{}]{}', '[{"x":'])
def test_reader_rejects_invalid_or_truncated_records(tmp_path, body):
    path = tmp_path/'invalid.json'
    path.write_text(body)
    with pytest.raises(ValueError):
        list(raw.stream(path, {}, chunk=3))


def test_sdk_intersection_and_partition_overlap(tmp_path):
    path = tmp_path/'splits.py'
    path.write_text("raise RuntimeError\ntrain_detect=['a','b']\ntrain_track=['c']\n"
                    "val=['d','e']\ntest=['f']\nmini_train=['a','d']\nmini_val=['e']\n")
    assert raw.sdk_partitions('v1.0-trainval', path) == ({'a', 'b', 'c'}, {'d', 'e'})
    assert raw.sdk_partitions('v1.0-mini', path) == ({'a'}, {'d', 'e'})
    with pytest.raises(ValueError):
        raw.sdk_partitions('v1.0-test', path)
    path.write_text(path.read_text().replace("['d','e']", "['a','e']"))
    with pytest.raises(ValueError, match='Overlapping'):
        raw.sdk_partitions('v1.0-trainval', path)


def chains(names, lengths):
    scenes, samples = {}, {}
    for k, (name, n) in enumerate(zip(names, lengths)):
        labels = [f'f{k}_{i}' for i in range(n)]
        scenes[name] = dict(token=name, name=name, first_sample_token=labels[0],
                            last_sample_token=labels[-1], nbr_samples=n, log_token=f'log{k}')
        for i, token in enumerate(labels):
            samples[token] = dict(token=token, scene_token=name, timestamp=1000000+500000*i+k*1000,
                                  prev=labels[i-1] if i else '', next=labels[i+1] if i+1 < n else '')
    return scenes, samples


def test_scene_chains_remain_contiguous_with_simultaneous_drives():
    scenes, samples = chains(['a','b','c'], [8,9,10])
    groups = raw.Split({'a','b'}, {'c'})
    ordered, shared, jumps = raw.chronology(scenes, samples, groups)
    # Only b's final transition stays adjacent in a global timestamp sort.
    assert jumps == [14, 0] and not shared
    assert len(ordered.train) == 17 and len(ordered.val) == 10
    assert [i for i in range(17) if raw.eligible(ordered.train, i)] == [2,3,10,11,12]
    scenes['c']['log_token'] = 'log0'
    assert raw.chronology(scenes, samples, groups)[1] == ['log0']
    samples['f1_2']['prev'] = 'f0_1'
    with pytest.raises(ValueError, match='Broken sample link'):
        raw.chronology(scenes, samples, groups)


def test_missing_scene_and_orphan_and_split_overlap_fail_closed():
    scenes, samples = chains(['a','b'], [7,7])
    for groups in [raw.Split({'a'}, {'b','c'}), raw.Split({'a','b'}, {'b'})]:
        with pytest.raises(ValueError, match='scene set'):
            raw.chronology(scenes, samples, groups)
    samples['orphan'] = samples['f0_0'].copy()
    with pytest.raises(ValueError, match='chain'):
        raw.chronology(scenes, samples, raw.Split({'a'}, {'b'}))


def test_clock_tolerance_and_partial_horizons():
    scenes, samples = chains(['a','b'], [7,8])
    values = raw.chronology(scenes, samples, raw.Split({'a'}, {'b'}))[0].train
    assert raw.eligible(values, 2)
    values[6]['timestamp'] += 300000
    assert raw.eligible(values, 2)
    values[6]['timestamp'] += 1
    assert not raw.eligible(values, 2)
    assert not raw.eligible(values, 1) and not raw.eligible(values, 3)


def test_mislabelled_camera_clock_and_log_fail_before_file_reads():
    names = {'anchor': 'drive'}
    rows = [dict(is_key_frame=True, token=c, calibrated_sensor_token=c, sample_token='anchor',
            timestamp=10000, width=16, height=8, ego_pose_token=c,
            filename=f'samples/{c}/drive__{c}__10000'+('.pcd.bin' if c == raw.LIDAR else '.jpg'))
            for c in raw.SENSORS]
    channels = {c: c for c in raw.SENSORS}
    table, clocks = raw.select_shots(rows, names, channels, names)
    assert len(table['anchor']) == len(clocks) == 7
    rows[0]['timestamp'] += 1
    with pytest.raises(ValueError, match='clock/log'):
        raw.select_shots(rows, names, channels, names)
    rows[0]['timestamp'] -= 1
    rows[0]['filename'] = rows[0]['filename'].replace('drive', 'other')
    with pytest.raises(ValueError, match='clock/log'):
        raw.select_shots(rows, names, channels, names)


def test_binary_masks_and_class_support_are_strict(tmp_path):
    gt = np.zeros(window.SHAPE, np.uint8)
    mask = np.zeros(window.SHAPE, np.uint8)
    path = tmp_path/'labels.npz'
    mask[0,0,0] = 2
    np.savez(path, semantics=gt, mask_camera=mask)
    with pytest.raises(ValueError, match='Nonbinary'):
        window.read_target(path)
    mask[0,0,0] = 1
    gt[0,0,0] = 255
    np.savez(path, semantics=gt, mask_camera=mask)
    with pytest.raises(ValueError, match='visible'):
        window.read_target(path)
    mask[0,0,0] = 0
    mask[1,1,1] = 1
    np.savez(path, semantics=gt, mask_camera=mask)
    _, kept = window.read_target(path)
    assert kept.dtype == bool and kept.sum() == 1


def fake_tables(root, with_files=False):
    version = 'v1.0-trainval'
    target = root/version
    target.mkdir(parents=True)
    scenes, samples = chains(['tinyA', 'tinyB'], [8,9])
    sensors = [dict(token=name, channel=name) for name in raw.SENSORS]
    identity = dict(rotation=[1.,0.,0.,0.], translation=[0.,0.,0.])
    calibration = [dict(token=key, sensor_token=key, **identity,
                        camera_intrinsic=[[8.,0.,8.],[0.,8.,4.],[0.,0.,1.]])
                   for key in raw.SENSORS]
    logs = [dict(token=r['log_token']) for r in scenes.values()]
    poses, shots = [], []
    for t, s in enumerate(samples.values()):
        for j, key in enumerate(raw.SENSORS):
            label = s['token']+'_'+key
            extension = '.pcd.bin' if key == raw.LIDAR else '.jpg'
            file = 'samples/'+key+'/'+label+extension
            row = dict(token=label, sample_token=s['token'], calibrated_sensor_token=key,
                       ego_pose_token=label, timestamp=s['timestamp']+j-6, filename=file,
                       is_key_frame=True, height=8, width=16)
            shots.append(row)
            poses.append(dict(token=label, timestamp=row['timestamp'], **identity))
            if with_files:
                (root/file).parent.mkdir(parents=True, exist_ok=True)
                if key != raw.LIDAR:
                    Image.new('RGB', (16,8), (t, 32, j)).save(root/file)
                elif s['scene_token'] == 'tinyA' and t in (2,3):
                    np.array([[0.,0.,4.,1.,2.]], np.float32).tofile(root/file)
        if with_files:
            path = root/'gts'/s['scene_token']/s['token']
            path.mkdir(parents=True)
            gt = np.zeros(window.SHAPE, dtype=np.uint8)
            gt[0,0,0] = t
            mask = np.zeros_like(gt, dtype=bool)
            mask[0,0,0] = True
            np.savez_compressed(path/'labels.npz', semantics=gt, mask_camera=mask)
    tables = dict(sample_data=shots, calibrated_sensor=calibration, scene=list(scenes.values()),
                  sample=list(samples.values())[::-1], log=logs, sensor=sensors, ego_pose=poses)
    for name, rows in tables.items():
        (target/(name+'.json')).write_text(json.dumps(rows))
    return target


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(raw, 'sdk_partitions', lambda version: raw.Split({'tinyA'}, {'tinyB'}))


def test_real_loader_masks_history_depth_and_scoring_boundaries(tmp_path, split):
    fake_tables(tmp_path, with_files=True)
    train, val = window.build_datasets(tmp_path)
    assert train.indices == (2,3) and val.indices == tuple(range(9))
    assert train.file_count == {'rgb': 48, 'labels': 8, 'lidar': 2}
    assert val.file_count == {'rgb': 54, 'labels': 9}
    assert train.identity != val.identity
    assert sum(x[-1] for x in val.valid) == 3
    assert val.valid[1] == (True, False, False, False, False)
    assert all(val.valid[2]) and not any(val.valid[-1][1:])
    with patch('numpy.load', side_effect=AssertionError('GT read in validation inputs')), \
         patch('numpy.fromfile', side_effect=AssertionError('depth read in validation inputs')):
        batch = val.batch([0,1,2])
        assert set(batch) == window.adapter['INPUT_KEYS']
        assert batch['image_valid'][:,0].tolist() == [False, True, True]
        assert not batch['rgb'][0,0].any() and batch['rgb'][0,1].any()
        assert (batch['gaps'] > 0).sum(1).tolist() == [0,1,2]
        np.testing.assert_array_equal(batch['K'][0,0,0].numpy(), np.eye(3))
    supervised = train.batch([0,1])
    assert supervised['gt'][:,:,0,0,0].tolist() == [[2,3,4,5,6],[3,4,5,6,7]]
    assert supervised['gt'].dtype == torch.uint8 and supervised['mask'].dtype == torch.bool
    assert supervised['token'] == ['f0_2','f0_3']
    target = window.adapter['prepare_targets'](supervised, train, 'cpu')
    assert target.lidar_depth.shape == (12,16,44)
    assert (target.lidar_depth == 4.).sum() == 12
    assert train.class_counts.tolist() == [1]*8+[0]*10
    assert train.weights[-1] == 1.
    assert val.targets(0)[0][0,0,0] == 8
    with pytest.raises(ValueError, match='Validation'):
        _ = val.weights
    with pytest.raises(ValueError, match='outside'):
        val.frame('f0_2', '', None, None)
    with pytest.raises(ValueError, match='outside'):
        train.frame('f0_1', '', None, None)
    with pytest.raises(ValueError, match='geometry'):
        train.frame('f0_2', supervised['lidar_path'][0], np.zeros((6,3,3)), np.zeros((6,4,4)))
    with pytest.raises(ValueError):
        window.collate([train[0], val[0]])
    with pytest.raises(ValueError):
        window.collate([train[0], train[0]])
    with pytest.raises(IndexError):
        _ = val[-1]


@pytest.mark.parametrize('case', ['duplicate', 'alias', 'path', 'clock', 'missing', 'foreign',
                                   'timestamp', 'size'])
def test_raw_sensor_leakage_and_geometry_guards(tmp_path, split, case):
    table = fake_tables(tmp_path)
    path = table/'sample_data.json'
    rows = json.loads(path.read_text())
    if case == 'duplicate':
        rows.append(rows[0].copy())
    if case == 'alias':
        rows[7]['filename'] = rows[0]['filename']
    if case == 'path':
        rows[0]['filename'] = '../'+rows[0]['filename']
    if case == 'clock':
        rows[0]['timestamp'] += 10
    if case == 'missing':
        rows.pop(3)
    if case == 'foreign':
        rows[0]['sample_token'] = 'outside'
    if case == 'timestamp':
        rows[6]['timestamp'] = -12
    if case == 'size':
        rows[0]['height'] = 0
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        window.build_datasets(tmp_path, check_files=False)


def test_same_metadata_identity_after_relocating_and_validating_paths(tmp_path, split):
    first, second = tmp_path/'first', tmp_path/'second'
    fake_tables(first)
    fake_tables(second)
    a, b = window.build_datasets(first, check_files=False)
    u, v = window.build_datasets(second, check_files=False)
    assert a.identity == u.identity and b.identity == v.identity
    assert a.infos[0]['occ_path'] != u.infos[0]['occ_path']
    with pytest.raises(FileNotFoundError):
        window.build_datasets(first)


def test_hardlink_across_splits_rejected(tmp_path, split):
    fake_tables(tmp_path, with_files=True)
    image = tmp_path/'samples'/'CAM_FRONT'
    target = image/'f1_0_CAM_FRONT.jpg'
    target.unlink()
    os.link(image/'f0_0_CAM_FRONT.jpg', target)
    with pytest.raises(ValueError, match='hard link'):
        window.build_datasets(tmp_path)


def test_bytes_count_matches_native_payload_and_ledger(tmp_path, split):
    fake_tables(tmp_path, with_files=True)
    train, val = window.build_datasets(tmp_path)
    row = next(audit.records(train))
    assert row['frame'] == 0 and row['sample'] == '' and not row['eligible']
    cost = audit.budget(8,2,9,3,batch=2,workers=0)
    supervised = train.batch([0,1])
    total = sum(x.numel()*x.element_size() for x in supervised.values() if torch.is_tensor(x))
    assert total == cost['train_supervised_batch_bytes']
    assert cost['final_batch'] == 2 and cost['prefetch_payload_bytes'] == 0
    assert cost['val_predictions_collected_bytes'] == 9*5*200*200*16
    assert cost['val_confusion_accumulator_bytes'] == 5*18*18*8
    finite = audit.budget(28130,23930,6019,5119)
    assert finite['batches_per_epoch'] == 5983 and finite['final_batch'] == 2
    assert finite['train_expanded_archive_bytes'] > 280*(1 << 30)
