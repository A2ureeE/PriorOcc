"""Real tensor layouts, including a warm/cold batch with interleaved scenes."""
from pathlib import Path
import runpy

import numpy as np
import pytest
import torch

from tools.eval import ego_motion, eval_real_nuscenes_v7 as b
from tools.eval.check_priorocc_v7_images import normalized


adapter = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             'projects/mmdet3d_plugin/models/model_utils/priorocc_student_inputs.py'))
inputs = adapter['prepare_inputs']
targets = adapter['prepare_targets']


def window(lengths):
    n = len(lengths)
    rgb = torch.arange(1, 12*n+1, dtype=torch.uint8).view(n, 2, 6, 1, 1, 1)
    poses = torch.eye(4).repeat(n, 2, 1, 1)
    k = torch.eye(3).repeat(n, 2, 6, 1, 1)
    k[..., 0, 0] = 400.
    k[..., 1, 1] = 380.
    s2e = torch.eye(4).repeat(n, 2, 6, 1, 1)
    s2e[..., 1, 3] = torch.arange(n*12).view(n, 2, 6)
    gaps = torch.zeros((n, 2), dtype=torch.float64)
    for i, count in enumerate(lengths):
        if count:
            poses[i, -count:, 0, 3] = 1.+i
            gaps[i, -count:] = .5
    return dict(token=[f'scene-{i}' for i in range(n)], K=k, s2e=s2e, prev2cur=poses, gaps=gaps,
                rgb=rgb.expand(n, 2, 6, 256, 704, 3),
                image_valid=torch.tensor([[length > 0, True] for length in lengths]))


def test_compaction_normalization_frustum_and_pairing():
    data = window([2, 0, 1])
    x = inputs(data, 'cpu')
    assert x.history_rows == (0, 2)
    for t, frame, indices in [(1, x.current, [0, 1, 2]), (0, x.previous, [0, 2])]:
        assert frame.prior is None
        assert frame.rgb.shape == (6*len(indices), 3, 256, 704)
        for j, i in enumerate(indices):
            r = slice(6*j, 6*j+6)
            torch.testing.assert_close(frame.rgb[r], normalized(data['rgb'][i, t], 'cpu'), rtol=0, atol=0)
            ref = b.make_frustum_ego(data['s2e'][i, t], data['K'][i, t], 'cpu')
            torch.testing.assert_close(frame.points[r], ref, rtol=0, atol=0)
    y = list(x.observations(torch.tensor([3, 4, 5]), torch.tensor([1, 2]), ego_motion.extrapolate))
    assert [int(item[0][0]) for item in y] == [1, 4, 2]
    assert [item[2] for item in y] == [False, True, False]
    np.testing.assert_array_equal(y[0][1].forecast, ego_motion.predict(x.prev2cur[0], x.gaps[0], 'acceleration'))
    np.testing.assert_array_equal(y[1][1], np.eye(4))
    np.testing.assert_array_equal(y[2][1], x.prev2cur[2, 1])
    with pytest.raises(ValueError):
        x.training_maps(None, None, 'cpu')
    with pytest.raises(ValueError):
        list(x.observations(torch.ones(3), torch.ones(3), ego_motion.extrapolate))


def test_cold_start_has_no_previous_features_or_labels():
    data = window([0])
    x = inputs(data, 'cpu')
    assert x.previous is None
    assert list(x.observations(torch.zeros(1), None, None))[0][-1]
    for key in ('gt', 'mask', 'seg_target', 'subcell_target', 'foreground_target',
                'seg_input', 'lidar_path', 'future_poses'):
        with pytest.raises(ValueError):
            inputs(dict(data, **{key: object()}), 'cpu')
    with pytest.raises(ValueError):
        inputs(data, 'cpu', training=True)
    data['prev2cur'][0, 1, 0, 3] = 1.
    with pytest.raises(ValueError):
        inputs(data, 'cpu')


def test_train_labels_do_not_enter_spatial_or_motion_data():
    d = window([2])
    d['subcell_target'] = torch.full((1, 6, 17, 32, 88), 3, dtype=torch.uint8)
    d['lidar_path'] = ['frame.bin']
    d['gt'] = torch.zeros(1, 5, 200, 200, 16, dtype=torch.uint8)
    d['mask'] = torch.ones_like(d['gt'], dtype=torch.bool)

    class Spy:
        def frame(self, token, path, k, s2e):
            assert token == 'scene-0' and path == 'frame.bin'
            np.testing.assert_array_equal(s2e, d['s2e'][0, 1].numpy())
            return torch.full((6, 16, 44), 10.)

    y = targets(d, Spy(), 'cpu')
    assert y.foreground_target is None
    fg = dict(d,foreground_target=torch.full((1,6,2,16,44),12,dtype=torch.int16))
    del fg['subcell_target']
    assert targets(fg,Spy(),'cpu').foreground_target.shape==(6,2,16,44)
    with pytest.raises(ValueError):
        targets(dict(fg,foreground_target=fg['foreground_target'].byte()),Spy(),'cpu')
    assert y.lidar_depth.shape == (6, 16, 44)
    assert y.subcell_target.shape == (6, 17, 32, 88)
    assert y.gt.shape[1] == 5 and y.seg_target is None
    first = inputs(d, 'cpu', training=True)
    d['gt'].fill_(11)
    d['subcell_target'].zero_()
    again = inputs(d, 'cpu', training=True)
    assert first.current.prior is first.previous.prior is None
    torch.testing.assert_close(first.current.rgb, again.current.rgb)
    torch.testing.assert_close(first.previous.points, again.previous.points)
    np.testing.assert_array_equal(first.prev2cur, again.prev2cur)


def test_direct_prior_needs_opt_in_and_matches_valid_rows():
    batch = window([0, 2])
    batch['seg_input'] = torch.arange(24.).view(2, 2, 6, 1, 1, 1).expand(2, 2, 6, 51, 16, 44)
    with pytest.raises(ValueError):
        inputs(batch, 'cpu')
    x = inputs(batch, 'cpu', direct=True)
    assert x.previous.prior.shape == (6, 51, 16, 44)
    torch.testing.assert_close(x.previous.prior, batch['seg_input'][1, 0])
    torch.testing.assert_close(x.current.prior[6:], batch['seg_input'][1, 1])


def test_lidar_z_buffer_at_pixel_and_depth_boundaries():
    pose = np.eye(4, dtype=np.float32)
    camera = np.repeat(pose[None], 6, axis=0)
    k = np.tile(np.eye(3, dtype=np.float32), (6, 1, 1))
    sizes = np.tile([256, 704], (6, 1))
    xyz = np.array([[0, 0, 11], [0, 0, 1], [0, 0, .99], [31, 0, 2],
                    [31.5*45, 0, 45], [-2, 0, 2]], dtype=np.float32)
    depth = adapter['project_depth'](xyz, pose, camera, k, sizes)
    assert depth.shape == (6, 16, 44)
    assert (depth[:, 0, 0]==1.).all() and (depth[:, 0, 1]==2.).all()
    assert np.count_nonzero(depth)==12
    with pytest.raises(ValueError):
        adapter['project_depth'](xyz, pose, camera, k, np.zeros((6, 2)))


def test_training_metadata_matches_tokens_paths_and_camera_order(tmp_path):
    names = adapter['CAMERAS']
    source = tmp_path/'samples/LIDAR_TOP/a.bin'
    source.parent.mkdir(parents=True)
    np.asarray([[0, 0, 1., 1., 0.]], np.float32).tofile(source)
    k = np.tile(np.eye(3, dtype=np.float32), (6, 1, 1))
    k[:, 0, 0] += np.arange(6)
    info = dict(token='a', lidar2ego_rotation=[1.,0.,0.,0.],
                lidar2ego_translation=[0.,0.,2.], lidar_path=str(source),
                cams={key:dict(cam_intrinsic=k[j]) for j,key in enumerate(names)})
    sensors = {'a':{key:dict(height=256, width=704) for key in names}}
    sensors['a']['LIDAR_TOP'] = dict(filename='samples/LIDAR_TOP/a.bin')
    table = adapter['LidarProjector'].from_infos([info],sensors,tmp_path)
    camera = np.tile(np.eye(4, dtype=np.float32), (6, 1, 1))
    assert (table.frame('a',source,k,camera)[:,0,0]==3.).all()
    with pytest.raises(ValueError):
        table.frame('dev',source,k,camera)
    with pytest.raises(ValueError):
        table.frame('a',source,k[::-1],camera)
    with pytest.raises(ValueError):
        table.frame('a',tmp_path/'other.bin',k,camera)
    with pytest.raises(ValueError):
        adapter['LidarProjector'].from_infos([info,info],sensors,tmp_path)
