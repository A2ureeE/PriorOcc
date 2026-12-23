"""Projection controls with synthetic nuScenes-format data, CPU only."""
import importlib.util
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / 'tools/eval/probe_surface_projection.py'
spec = importlib.util.spec_from_file_location('probe_surface_projection', SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def camera():
    # Resized/cropped projection has focal length 500 and centre (343.5,136).
    return dict(sensor2lidar_rotation=[[0, 0, 1], [1, 0, 0], [0, 1, 0]],
                sensor2lidar_translation=[0., .2, 0.],
                cam_intrinsic=[[500/.44, 0, 343.5/.44], [0, 500/.44, 276/.44], [0, 0, 1]])


def test_directions_use_at_most_two_locations_and_preserve_same_bin_pairs():
    uv = np.array([[1., 2.], [14., 2.], [1., 12.], [14., 12.], [21., 1.], [22., 5.]])
    modes, mixed, three, same = probe.directions(uv, np.array([2, 3, 2, 5, 8, 9]),
                                                 np.array([7, 7, 15, 11, 4, 4]))
    center, spatial, semantic, pixel, exact_depth = modes
    np.testing.assert_array_equal(mixed, [1, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(three, mixed)
    np.testing.assert_array_equal(same, [1, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(center[:4], np.full((4, 2), 7.5))
    np.testing.assert_allclose(spatial[:4], [[1, 7], [14, 7]] * 2)
    np.testing.assert_allclose(semantic[:4], [[7.5, 2]] * 2 + [[7.5, 12]] * 2)
    np.testing.assert_array_equal(semantic[4:], spatial[4:])
    np.testing.assert_array_equal(center, exact_depth)
    np.testing.assert_array_equal(pixel, uv)


def test_camera_pose_z_buffer_and_image_bounds():
    rot = probe.rotation([2 ** -.5, 0, 0, 2 ** -.5])
    np.testing.assert_allclose(rot, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
    translation = np.array([3., 5., -.5])
    lidar = np.array([[30., .2, 0.], [15., .2, 0.], [5., 9., 0.], [-1., .2, 0.]])
    xyz = lidar @ rot.T + translation
    ids, uv, d, rays, eye = probe.project_view(xyz, camera(), rot, translation)
    assert ids.tolist() == [1]  # The nearest point wins even without a class label.
    np.testing.assert_allclose(uv, [[343.5, 136.]])
    np.testing.assert_allclose(np.column_stack((uv * d[:, None], d)) @ rays.T + eye,
                               xyz[ids], atol=1e-10)


def test_destination_errors_keep_all_votes_in_denominator():
    lookup = np.array([7, 7, 11, 17, 255, 255])
    src = np.zeros(6, int)
    placed = np.tile([0, 1, 2, 3, 4, -1], (len(probe.MODES), 1))
    no = src.astype(bool)
    stats = probe.measure(lookup, src, no, no, no, placed)
    assert stats['all', 'center'].tolist() == [6, 1, 2, 1, 1, 2, 1, 1]
    assert 'static' not in probe.summarize(stats)
    assert probe.voxel_ids(np.array([[-40.01, 0, 0], [40, 0, 0], [-40, -40, -1]])).tolist() == [-1, -1, 0]


def test_end_to_end_distinct_pixels_and_multicamera_deduplication(tmp_path):
    sample = tmp_path / 'samples/LIDAR_TOP'
    gt = tmp_path / 'gts/scene-0001/token'
    sample.mkdir(parents=True)
    gt.mkdir(parents=True)
    # Two surfaces share a patch and a depth bin but lie in distinct voxels.
    pts = np.array([[30.25, .2 + u * 30.25 / 500, 0., 0., 0.] for u in (-6.5, 6.5)], '<f4')
    pts.tofile(sample / 'test.pcd.bin')
    labels = np.full(probe.SHAPE, 17, dtype=np.uint8)
    labels[175, 99, 2], labels[175, 101, 2] = 7, 15
    np.savez(gt / 'labels.npz', semantics=labels, mask_camera=np.ones_like(labels))
    info = dict(lidar2ego_rotation=[1., 0., 0., 0.], lidar2ego_translation=[0., 0., 0.],
                cams={name: camera() for name in probe.CAMERAS}, token='token', timestamp=1,
                lidar_path='data/nuscenes/samples/LIDAR_TOP/test.pcd.bin',
                occ_path='data/nuscenes/gts/scene-0001/token')
    with (tmp_path / 'bevdetv2-nuscenes_infos_val.pkl').open('wb') as file:
        pickle.dump(dict(infos=[info]), file)
    report = tmp_path / 'out/projection.json'
    subprocess.run([sys.executable, '-B', str(SCRIPT), '--root', str(tmp_path),
                    '--output', str(report), '--limit', '0'], check=True)
    scores = json.loads(report.read_text())['groups']
    assert scores['same_bin']['center']['returns'] == 12
    assert scores['same_bin']['center']['measured_voxels'] == 2
    assert 'mixed_3plus' not in scores
    assert scores['all']['center']['free_pct'] == 100
    assert scores['all']['subcell'] == scores['all']['opposite'] == scores['all']['center']
    for group in ('mixed', 'same_bin', 'pedestrian', 'static'):
        for mode in ('semantic2', 'spatial2', 'pixel'):
            assert scores[group][mode]['recovered_voxels_pct'] == 100
    # Mask the foreground. The farther return at its pixel must stay hidden.
    labels[175, 99, 2] = 255
    far = np.array([[35.25, .2 - 6.5 * 35.25 / 500, 0., 0., 0.]], '<f4')
    labels[188, 99, 2] = 7
    np.savez(gt / 'labels.npz', semantics=labels, mask_camera=np.ones_like(labels))
    np.vstack((pts, far)).tofile(sample / 'test.pcd.bin')
    after = probe.summarize(probe.frame(info, tmp_path))
    assert 'pedestrian' not in after
    assert after['all']['pixel']['returns'] == 6

    # Four pixels. The largest image spread is horizontal but falls inside
    # one voxel column. Only the vertical class split resolves both heights.
    info['lidar2ego_translation'] = [0., 0., .2]
    points = [[15.25, .2 + u * 15.25 / 500, v * 15.25 / 500, 0., 0.]
              for u in (-6.5, 6.5) for v in (-5., 5.)]
    np.array(points, '<f4').tofile(sample / 'test.pcd.bin')
    labels[:] = 17
    labels[138, 100, 2], labels[138, 100, 3] = 7, 15
    np.savez(gt / 'labels.npz', semantics=labels, mask_camera=np.ones_like(labels))
    rich = probe.summarize(probe.frame(info, tmp_path))['mixed_3plus']
    assert rich['semantic2']['measured_voxels'] == 2
    assert rich['semantic2']['recovered_voxels_pct'] == 100
    assert rich['spatial2']['recovered_voxels_pct'] == 50
