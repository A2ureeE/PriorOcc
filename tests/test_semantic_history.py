"""The real Next matcher, feature correction and decoder on CPU."""
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch
import torch.nn.functional as F

pkg = types.ModuleType('_history_test')
pkg.__path__ = [str(Path(__file__).resolve().parents[1] /
                    'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
history = importlib.import_module('_history_test.semantic_history')
tracks = importlib.import_module('_history_test.semantic_tracks')
predict = importlib.import_module('_history_test.ego_residual').EgoResidualPredictor


def sample():
    # Same column in two scenes, opposite motion in XY, moves over 4m.
    p = torch.zeros(2, 17, 25, 49)
    p[:, 4, 11:14, 23:26] = 1.
    priors = [torch.stack((p[0].roll((-2*i, -7*i), (1, 2)),
                           p[1].roll((2*i, 7*i), (1, 2)))) for i in range(3)]
    features = [q[:, 4:5].clone().requires_grad_() for q in priors]
    return features, priors


@pytest.mark.parametrize('local,lean,registration,passage_mode', [
    (False, False, None, None), (True, False, None, None), (True, True, None, None),
    (True, False, 'register', None), (True, False, 'regional', None), (True, False, 'adaptive', None),
    (True, True, None, 'signed'), (True, True, None, 'distance'), (True, True, None, 'balanced'),
    (True, True, None, 'ground-lift'), (True, True, None, 'depth-rows'),
    (True, True, None, 'footprint-ground'), (True, True, None, 'footprint-clipped')])
def test_next_detector_from_lifted_maps_to_all_losses_and_inference(
        monkeypatch, local, lean, registration, passage_mode):
    """Only replace the camera projection, encoder and classifier dependencies."""
    import runpy
    from types import SimpleNamespace as NS

    root = Path(__file__).resolve().parents[1]
    configs = root / 'projects/configs/priorocc'
    modules = root / 'projects/mmdet3d_plugin/models'
    d = modules / 'detectors'
    model_args = {}
    for suffix in ('r50-lite', 'r50-prior', 'r50-height', 'next'):
        cfg = runpy.run_path(str(configs / f'priorocc-4d-{suffix}.py'))
        model_args.update(cfg['model'])
    if lean:
        lean_cfg = runpy.run_path(str(configs / 'priorocc-4d-next-subcell-lean.py'))
        assert lean_cfg['_base_'] == ['./priorocc-4d-next-subcell.py']
        model_args.update(lean_cfg['model'])
    if registration:
        model_args['prior_registration'] = registration
    rows = passage_mode in ('depth-rows', 'footprint-clipped')
    ground = rows or passage_mode in ('ground-lift', 'footprint-ground')
    balanced = passage_mode == 'balanced' or ground
    if ground:
        cfg = runpy.run_path(str(configs / 'priorocc-4d-next-ground-lift.py'))
        assert cfg['_base_'] == ['./priorocc-4d-next-directional.py']
        if passage_mode in ('footprint-ground', 'footprint-clipped'):
            cfg = runpy.run_path(str(configs / f'priorocc-4d-next-{passage_mode}.py'))
            assert cfg['_base_'] == ['./priorocc-4d-next-footprint.py']
        if passage_mode == 'depth-rows':
            cfg = runpy.run_path(str(configs / 'priorocc-4d-next-depth-rows.py'))
            assert cfg['_base_'] == ['./priorocc-4d-next-ground-lift.py']
        model_args.update(cfg['model'])
    if balanced:
        cfg = runpy.run_path(str(configs / 'priorocc-4d-next-balanced.py'))
        assert cfg['_base_'] == ['./priorocc-4d-next-subcell-lean.py']
        model_args.update(cfg['model'])
        passage_mode = 'signed'
    elif passage_mode:
        root_cfg = runpy.run_path(str(configs / 'priorocc-4d-next-root.py'))
        assert root_cfg['_base_'] == ['./priorocc-4d-next-subcell-lean.py']
        model_args.update(root_cfg['model'])
        cfg = runpy.run_path(str(configs / 'priorocc-4d-next-passage.py'))
        assert cfg['_base_'] == ['./priorocc-4d-next-root.py']
        if passage_mode == 'distance':
            cfg = runpy.run_path(str(configs / 'priorocc-4d-next-distance.py'))
            assert cfg['_base_'] == ['./priorocc-4d-next-passage.py']
        model_args.update(cfg['model'])
        assert model_args['passage'] == passage_mode
    if registration == 'adaptive':
        cfg = runpy.run_path(str(configs / 'priorocc-4d-next-register.py'))
        assert cfg['_base_'] == ['./priorocc-4d-next-subcell.py']
        assert cfg['model']['prior_registration'] == registration

    boost = model_args['occ_head']['dynamic_class_boost']
    assert boost == 1.

    class Injector:
        spatial_prior = True
        num_classes = 17
        loss_2d_seg = {}

        def __call__(self, x, return_raw, return_rows=False):
            if return_rows:
                detail = x[:, :1]*x.new_tensor([-.5, -.25, .25, .5])[None, :, None, None]
                return x, x[:, 1:], x[:, 1:], detail
            return x, x[:, 1:], x[:, 1:]

    ray = importlib.import_module('_history_test.ray_coupling')

    class Lift:
        center_bins = True
        order_from_prior = local
        grid_config = dict(x=[-40, 40, .4], y=[-40, 40, .4], z=[-1, 5.4, 6.4])
        if ground:
            grid_config = dict(x=[-9.8, 9.8, .4], y=[-9.8, 9.8, .4], z=[-1, 5.4, 6.4], depth=[1., 3., 1.])
        collapse_z = True
        out_channels = 2 if passage_mode else 1

        def __call__(self, view, sem_logits, pool_semantics, return_geometry=False,
                     ray_order=None, ray_sign=1., prior_registration=None, passage=None):
            assert pool_semantics
            assert prior_registration == registration
            assert not (lean and return_geometry)
            b, _, h, w = sem_logits.shape
            depth = sem_logits.new_zeros((b, 2, h, w))
            depth[:, 0] = 1.
            values = torch.cat((view[0][:, 0, :1], sem_logits), 1), depth, None
            points = sem_logits.new_zeros((b, 1, 2, h, w, 3)) if return_geometry else None
            if prior_registration:
                weights = ray.register_semantics(depth, (sem_logits*16).softmax(1), prior_registration)
                prior = weights * view[0][:, 0, :1]
                feat = torch.cat((view[0][:, 0, :1], prior), 1)
                return feat, depth, points, ray.local_split(depth, weights, ray_sign), weights
            if local:
                assert ray_order is None
                assignment = ray.local_split(depth, sem_logits.softmax(1), ray_sign)
            else:
                assignment = ray.couple(depth, sem_logits.softmax(1),
                                        ray_sign * ray_order(view[0][:, 0, :1]))
            features = values[0]
            if passage_mode:
                features = torch.cat((view[0][:, 0, :1], features), 1)
                if passage:
                    assert passage == passage_mode
                    code = ray.passage_code(sem_logits.roll(1, -1), passage == 'distance')
                    features = torch.cat((features, code), 1)
            return features, depth, points, assignment

        def get_mlp_input(self, *args):
            return None

    class Head(torch.nn.Module):
        in_dim, Dz, num_classes = 3, 1, 18

        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 18, 1)

        def forward(self, x):
            return self.conv(x).permute(0, 3, 2, 1).unsqueeze(3)

        def loss(self, logits, labels, mask, voxel_weights=None):
            return dict(loss_occ=F.cross_entropy(logits.reshape(-1, 18), labels.flatten()))

    class Base(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.semantic_injector = Injector()
            self.img_view_transformer = Lift()
            self.occ_head = Head()
            self.num_frame = kwargs['num_adj'] + 1
            self.upsample = self.pre_process = False
            self.with_prev = kwargs['with_prev']
            self.align_after_view_transfromation = kwargs['align_after_view_transfromation']

    patch = lambda key, v: monkeypatch.setitem(sys.modules, key, v)
    patch('mmdet3d.models', NS(DETECTORS=NS(register_module=lambda: lambda cls: cls)))
    patch('_next.detectors.bevdet_occ', NS(BEVDepth4DOCC=Base))
    patch('_next.model_utils.ego_residual', sys.modules[predict.__module__])
    patch('_next.model_utils.semantic_history', history)
    patch('_next.model_utils.ground_rows', importlib.import_module('_history_test.ground_rows'))
    patch('_next.model_utils.ground_lift', importlib.import_module('_history_test.ground_lift'))
    patch('_next.model_utils.ray_coupling', ray)
    patch('_next.model_utils.voxel_contrast', importlib.import_module('_history_test.voxel_contrast'))
    patch('_next.model_utils.semantic_injector', NS(semantic_ce=None))
    patch('_next.model_utils.prior_supervision', importlib.import_module('_history_test.prior_supervision'))
    lite = runpy.run_path(str(d / 'priorocc_4d_lite.py'), run_name='_next.detectors.lite')
    patch('_next.detectors.priorocc_4d_lite', NS(PriorOcc4DLite=lite['PriorOcc4DLite']))
    detector = runpy.run_path(str(d / 'priorocc_4d_next.py'), run_name='_next.detectors.next')
    model = detector[model_args['type']](**model_args)
    if passage_mode:
        prior = torch.rand(1, 17, 4, 3)
        with torch.no_grad():
            model.semantic_bev.weight.fill_(.1)
        base = model._semantic_residual(prior, None)
        torch.testing.assert_close(base, model._semantic_residual(prior, prior*0))
        assert model.surface_readout == ('balanced' if balanced else 'root')
        transform = ray.class_surface if balanced else ray.surface_amplitude
        torch.testing.assert_close(base, model.semantic_bev(transform(prior)))
        diff = model._semantic_residual(prior, prior) - base
        torch.testing.assert_close(diff[:, 0], -diff[:, 1])
        assert diff[:, 0].min() > 0
    assert model.xyz_gain.requires_grad == (not lean)
    assert any(k.startswith('ray_order.') for k in model.state_dict()) != local
    f, p = sample()
    if ground:
        p = [F.pad(x, (0, 0, 0, 24)) for x in p]
        f = [x[:, 4:5].clone().requires_grad_() for x in p]
    height = p[0].shape[-2]
    images = [torch.cat((x, c), 1).unsqueeze(1) for x, c in zip(f, p)]
    poses = torch.eye(4).repeat(2, 3, 1, 1)
    if ground:
        sensors = poses.clone()
        sensors[:, :, 2, 3] = -1.5
    bda = torch.eye(3).repeat(2, 1, 1)
    intrinsics = torch.eye(3).repeat(2, 3, 1, 1)
    inputs = [torch.cat(images, dim=1), sensors if ground else poses, poses, intrinsics, intrinsics,
              torch.zeros(2, 3, 3), bda]
    model.image_encoder = lambda x: (x, None)
    model.shift_feature = lambda x, *args: x
    captured = []
    def backbone(x):
        if passage_mode:
            assert x.size(1) == 6
            x = x[:, ::2]
        captured.append(x.detach())
        return x
    model.img_bev_encoder_backbone = backbone
    def neck(x, return_context):
        assert return_context
        low = F.avg_pool2d(x, 2, ceil_mode=True)
        return x, torch.cat((low, low), 1)
    model.img_bev_encoder_neck = neck
    gt = torch.full((2, 49, height, 1), 4, dtype=torch.long)
    future = torch.stack([gt]*4, dim=1)
    surface = torch.full((2, 1, height, 49), 11, dtype=torch.long)
    kwargs = dict(voxel_semantics=gt, mask_camera=torch.ones_like(gt), gt_surface=surface,
                  gt_surface_index=torch.zeros_like(surface), gt_semantic_2d_history=surface[:, None],
                  gt_surface_pairs=torch.full((*surface.shape, 4), -1, dtype=torch.long),
                  gt_free_index=torch.full_like(surface, -1)[..., None],
                  future_voxel_semantics=future, future_mask_camera=torch.ones_like(future))
    if balanced:
        kwargs['gt_pixel_links'] = torch.zeros_like(surface, dtype=torch.int32)
    if rows:
        kwargs['gt_semantic_2d_history'] = surface[:, None].repeat_interleave(4, -2)
    model.gradient_audit = {}
    losses = model.forward_train(img_inputs=inputs, **kwargs)
    assert ('loss_prior_rows' in losses) == rows
    if rows:
        assert losses['loss_prior_rows'] > 0
    assert losses['match_mass'] > 0 and losses['forecast_metres'] > 0
    assert {'loss_prior_current', 'loss_prior_surface', 'loss_semantic_overlap'} <= losses.keys()
    for t in (0.5, 1, 1.5, 2):
        assert f'loss_occ_future_{t}s' in losses and f'loss_prior_{t}s' in losses
    sum(v for k, v in losses.items() if k.startswith('loss')).backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in f)
    assert 'conflicts' in model.gradient_audit and 'loss_boundary' in losses
    for name, param in model.named_parameters():
        if lean and name == 'xyz_gain':
            assert param.grad is None
            continue
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
    with torch.no_grad():
        result = model.eval().simple_test(None, None, img=inputs, voxel_audit=not lean)
    if lean:
        assert 'voxel_off' not in result and 'voxel_swap' not in result
    else:
        assert (result['occ_current'][0] == result['voxel_off'][0]).all()
        assert (result['occ_current'][0] == result['voxel_swap'][0]).all()
    assert result['horizons_sec'] == [.5, 1., 1.5, 2.] and len(result['occ_future']) == 4
    torch.testing.assert_close(captured[0], captured[1])
    assert (captured[0][:, 1:, 12, 24] > 0).all()
    if balanced and not ground:
        with torch.no_grad():
            for policy in ('scene', 'local', 'source'):
                model.prior_recovery = policy
                trial = model.simple_test(None, None, img=inputs)
                assert len(trial['occ_future']) == 4
                torch.testing.assert_close(captured[0][:, 2:], captured[-1][:, 2:])
            model.prior_recovery = None
            for policy in ('local', 'context', 'along', 'across', 'reverse'):
                model.ground_policy = policy
                trial = model.simple_test(None, None, img=inputs)
                assert len(trial['occ_future']) == 4
                for old, new in zip([result['occ_current'], *result['occ_future']],
                                    [trial['occ_current'], *trial['occ_future']]):
                    for a, b in zip(old, new):
                        assert ((a == b) | (((a == 11) | (a == 13)) &
                                            ((b == 11) | (b == 13)))).all()
            model.ground_policy = None
            model.simple_test(None, None, img=inputs)
            torch.testing.assert_close(captured[0], captured[-1])

    # Current-frame training and eval can run without future labels or decoding.
    model.current_only = True
    model.train().zero_grad()
    now = model.forward_train(img_inputs=inputs, **{k:v for k,v in kwargs.items()
                                                   if not k.startswith('future_')})
    assert 'loss_boundary' in now and not any('future' in k for k in now)
    sum(v for k, v in now.items() if k.startswith('loss')).backward()
    assert model.semantic_bev.weight.grad.abs().sum() > 0
    assert model.forecaster.trunk[-1].weight.grad is None
    with torch.no_grad():
        just_current = model.eval().simple_test(None, None, img=inputs)
    assert not just_current['horizons_sec'] and not just_current['occ_future']
    assert (just_current['occ_current'][0] == result['occ_current'][0]).all()
    model.current_only = False

    # New window t+1 reuses t and t-.5. The classifier still runs anew.
    window = importlib.import_module('_history_test.image_cache').SemanticBEVWindow()
    next_inputs = [torch.cat((images[0].roll(2, -1), *images[:2]), 1), *inputs[1:]]
    with torch.no_grad():
        model.simple_test(None, None, img=inputs, image_window=window)
        new = model.simple_test(None, None, img=next_inputs, image_window=window)
        ref = model.simple_test(None, None, img=next_inputs)
    assert window.hits == window.lookups == 2
    if ground:
        for _, _, (local_bev, pair, depth, *detail) in window.frames:
            assert len(detail) == int(rows)
            assert local_bev.size(1) == 19 and pair.size(1) == depth.size(1) == 2
        torch.testing.assert_close(captured[-2], captured[-1])
        if rows:
            with torch.no_grad():
                for control in ('flat', 'flip', 'sharp'):
                    model.row_control = control
                    trial = model.simple_test(None, None, img=inputs)
                    assert len(trial['occ_future']) == 4
                model.row_control = None
    elif passage_mode:
        assert all(frame[-1].size(1) == 19 for frame in window.frames)
    assert (new['occ_current'][0] == ref['occ_current'][0]).all()
    for a, b in zip(new['occ_future'], ref['occ_future']):
        assert (a[0] == b[0]).all()


def test_frame_local_camera_times_and_geometry_sensitive_cache():
    # Two asynchronous cameras. Image order is camera-major, poses time-major.
    imgs = torch.arange(6.).view(1, 6, 1, 1, 1)
    poses = torch.eye(4).repeat(1, 6, 1, 1)
    sensors = poses.clone()
    poses[0, :, 0, 3] = torch.tensor([10., 10.1, 8., 8.3, 6., 6.2])
    intr = torch.eye(3).repeat(1, 6, 1, 1)
    inputs = [imgs, sensors, poses, intr, intr, torch.zeros(1, 6, 3), torch.eye(3)[None]]
    images, geom, transforms, _ = history.frame_geometry(inputs)
    assert images[1].flatten().tolist() == [1., 4.]
    torch.testing.assert_close(geom[1][0][0, :, 0, 3], torch.tensor([0., .3]))
    torch.testing.assert_close(transforms[0, :, 0, 0, 3], torch.tensor([0., -2., -4.]))
    cache = importlib.import_module('_history_test.image_cache').SemanticBEVWindow()
    model = torch.nn.Identity().eval()
    calls = []
    def project(image, geo, key):
        calls.append(key)
        return image, None, None, None
    with torch.no_grad():
        for i in range(3):
            cache.lift(model, images[i], geom[i], i, project)
        cache.lift(model, images[0], geom[0], 0, project)
        cache.lift(model, images[0], geom[1], 1, project)  # same pixels, new poses
        cache.lift(model, images[1], geom[1], 2, project)
    assert cache.hits == 1 and len(calls) == 5
    assert len(cache.frames) == 2 and not cache.previous


def learner():
    return history.SemanticTransport([.5, 1., 1.5, 2.], .4)


def test_shared_assignment_both_lags_and_counterfactual_stop():
    f, p = sample()
    model = learner()
    m = model(f, p)
    assert m.future.shape == (34, 4, 32, 2)
    assert m.confidence[4, 0] > 0 and m.confidence[21, 0] > 0
    assert m.future[4, -1, 0, 0] > 0 and m.future[21, -1, 0, 0] < 0
    assert not m.confidence[:4].any()
    # A stationary track can be confidently matched while predicting zero motion.
    stopped = model([f[0]]*3, [p[0]]*3)
    assert stopped.confidence.max() > .1 and not stopped.future.any()
    _, state = model.fuse([f[0]]*3, [p[0]]*3, stopped)
    assert state[:, 19].max() > .1 and not state[:, :19].any()
    empty = torch.zeros_like(p[0])
    for i in (1, 2):
        partial = list(p)
        partial[i] = empty
        measured = model(f, partial)
        assert measured.future[4, -1, 0, 0] > 0
        assert not measured.support[..., i-1].any()
    missing = model(f, [p[0], empty, empty])
    assert not missing.support.any() and not missing.future.any()
    x, state = model.fuse(f, [p[0], empty, empty], missing)
    assert not state.any()
    for a, b in zip(x, f):
        torch.testing.assert_close(a, b)


def test_no_class_specific_speeds_or_damping_at_initialization():
    f, p = sample()
    model = learner()
    base = model(f, p)
    for label in (2, 6, 7, 11, 16):
        result = model(f, [q.roll(label - 4, 1) for q in p])
        torch.testing.assert_close(result.future[label], base.future[4])
    torch.testing.assert_close(base.future[:, 3], 2*base.future[:, 1])
    wrong = model(f, [p[0], p[1].roll(3, 1), p[2].roll(3, 1)])
    assert not wrong.future.any()


def test_shared_motion_learns_from_forecast_and_current_without_flow_labels():
    torch.manual_seed(44)
    f, p = sample()
    f = [x.expand(-1, 8, -1, -1) for x in f]
    for x in p:
        x.requires_grad_()
    model = learner()
    head = predict(channels=3, hidden=48, steps=4, step_seconds=.5, track_gain=1.,
                   output_channels=36, semantic_context=True)
    m = model(f, p)
    features, change = model.fuse(f, p, m)
    bev = torch.stack(features).mean(0)[:, :3]
    context = F.avg_pool2d(features[0][:, :6], 2, ceil_mode=True)
    logits = torch.randn(2, 49, 25, 2, 18, requires_grad=True)
    pose = torch.eye(4).repeat(2, 1, 1)
    predictions = list(head(bev, logits, p, pose, pose, pose[:, :3, :3], return_grid=True,
                            matches=m, temporal=(context, change)))
    assert all(grid.shape == (2, 17, 25, 49, 2) for _, grid in predictions)
    with torch.no_grad():
        static = list(head(bev, logits, p, pose, pose, pose[:, :3, :3], return_grid='static',
                           matches=m, temporal=(context, change)))
        assert len(static) == len(predictions)
        for (scores, grid), (original, _) in zip(static, predictions):
            assert grid.shape == (2, 25, 49, 2)
            torch.testing.assert_close(scores, original)
    current_loss = sum(feat.square().mean() for feat in features)
    loss = current_loss + sum(y.square().mean() for y, _ in predictions)
    loss.backward()
    for name, layer in (('matching', model.association), ('trajectory', model.decode),
                        ('history', model.history_gate), ('residual', head.trunk)):
        grad = layer[-1].weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
    for x in p:
        assert torch.isfinite(x.grad).all()
    full = predict(hidden=48, steps=4, step_seconds=.5, semantic_context=True)
    total = sum(v.numel() for v in list(model.parameters()) + list(full.parameters())) + 17
    assert total + (64 + 1)*17 + 17*64 <= 89592


def test_distant_speckle_and_same_class_distractor_do_not_drive_the_scene():
    m = learner()
    p = torch.zeros(1, 17, 16, 80)
    p[0, 2, 8, 63] = 1.
    f = torch.ones(1, 64, 16, 80)
    near = p.roll(-2, -1)
    far = p.roll(-60, -1)
    # When appearances tie, a distant isolated return should not steal
    # the local correspondence. Long motion can still win on its merit.
    track = m([f]*3, [p, near + far, near.roll(-2, -1) + far])
    assert track.support[2, 0].min() > .9
    torch.testing.assert_close(track.history[2, 0, :, 0], torch.tensor([2., 4.]),
                               atol=.1, rtol=0.)
    unrelated = f.clone()
    unrelated[:, :32] *= -1
    noise = m([f, unrelated, unrelated], [p, far, far])
    assert noise.confidence.max() < .01 and noise.future.abs().max() < .1


def test_uniform_class_posterior_cannot_create_a_trajectory():
    f, p = sample()
    result = learner()(f, [torch.full_like(x, 1/17) for x in p])
    assert result.confidence.max() < 1e-5 and result.future.abs().max() < 1e-4
