"""Exercise the student metadata adapter without importing the detector registry."""
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


FILE = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'
SPEC = importlib.util.spec_from_file_location('student_window', FILE)
student = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(student)


BASE = 1_500_000_000_000_000
ORDER = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
         'CAM_BACK', 'CAM_BACK_RIGHT')


def frame(i, scene='a', height=900, width=1600):
    token = scene + str(i)
    stamp = BASE + i * 500000 + i * i * 1000
    yaw = [2**-.5, 0., 0., 2**-.5]
    origin = [1.e6, 2.e6 + i, 0.]
    lidar = f'samples/LIDAR_TOP/{token}.pcd.bin'
    info = dict(token=token, scene_token=scene, lidar_path=lidar, timestamp=BASE + i * 500000,
                ego2global_rotation=yaw, ego2global_translation=origin, cams={})
    rows = [dict(token=token + 'lidar', filename=lidar, sample_token=token,
                 timestamp=stamp, is_key_frame=True)]
    for j in reversed(range(6)):
        channel = ORDER[j]
        filename = f'samples/{channel}/{token}.png'
        row = dict(token=f'{token}_{j}', filename=filename, timestamp=stamp + 20000,
                   sample_token=token, is_key_frame=True, width=width, height=height)
        rows.append(row)
        info['cams'][channel] = dict(
            data_path='/old_mount/' + filename, timestamp=row['timestamp'], sample_data_token=row['token'],
            ego2global_rotation=yaw, ego2global_translation=[origin[0], origin[1] + .03125, 0.],
            sensor2ego_rotation=[1., 0., 0., 0.], sensor2ego_translation=[i, j, 1.],
            cam_intrinsic=np.array([[1000., 0., 799.5], [0., 900., 449.5], [0., 0., 1.]]))
    return info, rows


def test_history_uses_local_displacements_before_float32_conversion():
    frames = [frame(i) for i in range(3)]
    infos = [info for info,_ in frames]
    index = student.index_sensors(row for _,rows in frames for row in rows)
    for i,info in enumerate(infos):
        info['ego2global_translation'] = [1.e6,2.e6+i/64.,0.]
    result = student.student_window(infos,2,index)
    np.testing.assert_allclose(result['prev2cur'][:,:3,3],[[-1./64.,0.,0.]]*2,atol=1.e-10)


def test_lidar_alignment_camera_order_pixel_centers_and_measured_gaps():
    frames = [frame(i) for i in range(3)]
    infos = [info for info, _ in frames]
    index = student.index_sensors(row for _, rows in frames for row in rows)
    window = student.student_window(infos, 2, index)
    assert student.CAM_ORDER == ORDER
    assert window['history_length'] == 2 and window['image_valid'].tolist() == [True, True]
    assert window['s2e'].shape == (2, 6, 4, 4) and window['K'].shape == (2, 6, 3, 3)
    assert window['s2e'].dtype == window['K'].dtype == window['prev2cur'].dtype == np.float32
    for slot, i in enumerate((1, 2)):
        for j, channel in enumerate(ORDER):
            assert window['paths'][slot][j].endswith(f'{channel}/a{i}.png')
            # The camera-time ego has advanced .03125 m along the world Y axis.
            # Casting global translations to float32 first would erase it.
            np.testing.assert_allclose(window['s2e'][slot, j, :3, 3], [i+.03125, j, 1.], atol=1.e-6)
            np.testing.assert_allclose(window['K'][slot, j],
                                       [[440., 0., 351.5], [0., 256., 127.5], [0., 0., 1.]], atol=2.e-5)
            assert infos[i]['cams'][channel]['cam_intrinsic'][0, 2] == 799.5
    np.testing.assert_allclose(window['prev2cur'][:, :3, 3], [[-1., 0., 0.]] * 2, atol=1.e-5)
    np.testing.assert_array_equal(window['gaps'], np.diff([rows[0]['timestamp']/1.e6 for _, rows in frames]))
    assert not np.allclose(window['gaps'], .5)


def test_no_future_gt_or_second_previous_camera_access():
    class PastOnly:
        def __len__(self):
            return 100

        def __getitem__(self, item):
            assert 0 <= item <= 2, 'unexpected future or negative indexing'
            return infos[item]

    class NoLabels(dict):
        def __getitem__(self, key):
            assert key not in ('forecast', 'ann_infos', 'occ_path', 'next')
            return super().__getitem__(key)

        def get(self, key, default=None):
            assert key not in ('forecast', 'ann_infos', 'occ_path', 'next')
            return super().get(key, default)

    infos = []
    for i in range(3):
        info, rows = frame(i)
        info['lidar_timestamp'] = rows[0]['timestamp']
        for cam in info['cams'].values():
            cam.update(height=900, width=1600)
        infos.append(NoLabels(info))
    del infos[0]['cams']
    window = student.student_window(PastOnly(), 2)
    assert window['token'] == 'a2' and window['history_length'] == 2
    assert 'forecast' not in window


def test_boundary_resets_images_and_right_aligns_single_previous_increment():
    previous_scene = dict(scene_token='previous')
    a, a_rows = frame(0)
    b, b_rows = frame(1)
    infos = [previous_scene, a, b]
    index = student.index_sensors(a_rows + b_rows)
    cold = student.student_window(infos, 1, index)
    warm = student.student_window(infos, 2, index)
    assert cold['history_length'] == 0 and cold['image_valid'].tolist() == [False, True]
    assert cold['paths'][0] == ('',) * 6
    np.testing.assert_array_equal(cold['prev2cur'], np.tile(np.eye(4), (2, 1, 1)))
    assert not cold['gaps'].any()
    assert warm['history_length'] == 1 and warm['image_valid'].all()
    np.testing.assert_array_equal(warm['prev2cur'][0], np.eye(4))
    np.testing.assert_allclose(warm['prev2cur'][1, :3, 3], [-1., 0., 0.], atol=1.e-5)
    assert warm['gaps'][0] == 0. and warm['gaps'][1] > .5
    with pytest.raises(IndexError):
        student.student_window(infos, -1, index)


def test_missing_measurements_and_calibration_fail_without_silent_defaults():
    info, rows = frame(0)
    with pytest.raises(ValueError, match='lidar_timestamp'):
        student.student_window([info], 0)
    info['lidar_timestamp'] = rows[0]['timestamp']
    with pytest.raises(ValueError, match='height/width'):
        student.student_window([info], 0)
    with pytest.raises(ValueError, match='Duplicate'):
        student.index_sensors(rows + rows[:1])
    index = student.index_sensors(rows + [dict(rows[0], is_key_frame=False)])
    cam = info['cams'][ORDER[0]]
    cam['sample_data_token'] = 'other'
    with pytest.raises(ValueError, match='Wrong camera keyframe'):
        student.student_window([info], 0, index)
    cam['sample_data_token'] = rows[-1]['token']
    del cam['ego2global_rotation']
    with pytest.raises(ValueError, match='ego2global_rotation'):
        student.student_window([info], 0, index)


def test_out_of_order_missing_and_repeated_frames_are_rejected():
    a, ar = frame(0)
    b, br = frame(1)
    c, cr = frame(2)
    sensors = student.index_sensors(ar + br + cr)
    for infos in ([b, a], [a, c]):
        with pytest.raises(ValueError, match='gap'):
            student.student_window(infos, 1, sensors)
    with pytest.raises(ValueError, match='Repeated'):
        student.student_window([a, a], 1, sensors)
    b['prev'] = 'missing'
    with pytest.raises(ValueError, match='Broken sample link'):
        student.student_window([a, b], 1, sensors)


def test_rgb_is_relocated_in_cache_order_and_missing_frame_is_zero(tmp_path):
    info, rows = frame(0, height=5, width=8)
    for row in rows[1:]:
        path = tmp_path / row['filename']
        path.parent.mkdir(parents=True)
        j = ORDER.index(path.parent.name)
        Image.new('RGB', (8, 5), color=(j+11, j+21, j+31)).save(path)
    window = student.student_window([info], 0, student.index_sensors(rows), data_root=tmp_path)
    rgb = student.load_rgb(window)
    assert rgb.shape == (2, 6, 256, 704, 3) and rgb.dtype == np.uint8
    assert not rgb[0].any()
    for j in range(6):
        np.testing.assert_array_equal(rgb[1, j, 0, 0], [j+11, j+21, j+31])
    window['src_hw'][1, 0, 0] = 4
    with pytest.raises(ValueError, match='Image size'):
        student.load_rgb(window)
