"""3D attribution, measured endpoints, and the shared BEVPool operator."""
import ast
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

PLUGIN = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin'
ray = SimpleNamespace(**runpy.run_path(str(PLUGIN / 'models/model_utils/ray_coupling.py')))
surfaces = SimpleNamespace(**runpy.run_path(str(PLUGIN / 'datasets/pipelines/surface_targets.py')))


def test_depth_and_class_marginals_and_single_depth_limit():
    torch.manual_seed(10)
    d = torch.randn(5, 88, 4, 6).softmax(1)
    q = torch.randn(5, 17, 4, 6).softmax(1)
    order = torch.randn_like(q) * 10
    a, b = ray.couple(d, q, order)
    joint = d[:, :, None] * q[:, None] * (1 + a[:, :, None] * b[:, None])
    assert joint.min() >= 0
    torch.testing.assert_close(joint.sum(1), q)
    torch.testing.assert_close(joint.sum(2), d)
    assert not torch.equal(joint, d[:, :, None] * q[:, None])
    assert ray.couple(d, q, order * 0).tilt.count_nonzero() == 0
    d.zero_()
    d[:, 21] = 1.
    a, b = ray.couple(d, q, order)
    assert not (a * d).any()
    assert not ray.couple(d, q, torch.ones_like(q)).tilt.abs().gt(1e-6).any()


def test_ordered_split_matches_plackett_cdf_and_preserves_marginals():
    # Independent double-precision CDF oracle, with no secant factorization.
    torch.manual_seed(22)
    p = torch.randn(9, 88, 2, 3).softmax(1)
    q = torch.randn(9, 17, 2, 3).softmax(1)
    order = torch.randn_like(q)
    r, t = ray.ordered_split(p, q, order)
    joint = p[:, :, None] * q[:, None] * (1 + r[:, :, None] * t[:, None])
    s = .5 + .4999 * order.double().tanh()
    q64 = q.double() / q.double().sum(1, keepdim=True)
    b = (q64 * s).sum(1, keepdim=True)
    a = 1 - b
    x = p.double().cumsum(1) / p.double().sum(1, keepdim=True)
    v = 1 + 99 * (x + a)
    cdf = (v - (v.square() - 4 * 100 * 99 * x * a).sqrt()) / (2 * 99)
    near = cdf - F.pad(cdf[:, :-1], (0, 0, 0, 0, 1, 0))
    oracle = (near[:, :, None] * (q64 * (1 - s) / a)[:, None] +
              (p.double() - near)[:, :, None] * (q64 * s / b)[:, None])
    torch.testing.assert_close(joint, oracle.float(), rtol=1e-5, atol=2e-7)
    torch.testing.assert_close(joint.sum(1), q)
    torch.testing.assert_close(joint.sum(2), p)
    assert joint.min() >= 0
    assert ray.ordered_split(p, q, 0 * order).tilt.count_nonzero() == 0


def test_ordered_split_sparse_depth_saturation_and_backward():
    torch.manual_seed(11)
    d = (12 * torch.randn(32, 88, 2, 2)).requires_grad_()
    seg = (12 * torch.randn(32, 17, 2, 2)).requires_grad_()
    order = (12 * torch.randn_like(seg)).requires_grad_()
    p, q = d.softmax(1), seg.softmax(1)
    r, t = ray.ordered_split(p, q, order)
    joint = p[:, :, None] * q[:, None] * (1 + r[:, :, None] * t[:, None])
    assert joint.min() >= 0
    torch.testing.assert_close(joint.sum(1), q, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(joint.sum(2), p, atol=1e-6, rtol=1e-5)
    joint.square().sum().backward()
    for x in (d, seg, order):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    single = torch.zeros_like(p)
    single[:, 3] = 1.
    a = ray.ordered_split(single, q, order)
    labels = torch.full_like(single[:, 0], 3)
    logits = ray.conditional_logits(seg, a, labels)
    torch.testing.assert_close(logits.softmax(1), q, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(ray.conditional_logits(seg, a, -labels), seg)


def test_real_sgdm_is_invariant_to_within_group_permutations(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, 'mmcv.cnn', SimpleNamespace(build_conv_layer=None))
    monkeypatch.setitem(sys.modules, 'mmdet.models.backbones.resnet', SimpleNamespace(BasicBlock=None))
    cls = runpy.run_path(str(PLUGIN/'models/model_utils/depthnet.py'))['SemanticGatingModule']
    torch.manual_seed(0)
    gate = cls(256, 17).eval()
    assert sum(w.numel() for w in gate.parameters()) == 54336
    x = torch.rand(6, 256, 16, 44)
    logits = torch.zeros(6, 17, 16, 44)
    for i, label in enumerate((4, 7, 11, 13)):
        logits[:, label, :, i::4] = 6.
    with torch.no_grad():
        ref = gate(x, logits)
        for i, j in ((0, 1), (2, 3), (0, 2)):
            swap = logits.clone()
            swap[..., i::4], swap[..., j::4] = logits[..., j::4], logits[..., i::4]
            delta = (ref - gate(x, swap)).abs().max()
            if (i, j) == (0, 2):
                assert delta > .1
            else:
                assert delta < 1e-6


def test_no_hallucinated_far_target_from_same_pixel_or_unknown_occluder():
    # Each patch sees several returns at different pixels, or the same ray.
    coords = torch.tensor([[0., 0., 2.], [0., 0., 6.], [1., 0., 3.], [1., 0., 4.],
                           [2., 1., 5.], [4., 0., 2.], [4., 0., 3.], [5., 1., 2.1]])
    c = torch.tensor([7, 4, 255, 4, 11, 6, 11, 7])
    ids = torch.arange(len(c))
    args = ((4, 8), 4, [1., 9., .5])
    _, first = surfaces.nearest_surface(coords, c, *args, ids)
    out = surfaces.surface_pairs(coords, c, ids, first, *args)
    assert out.tolist() == [[[2, 8, 11, 4], [2, -1, -1, -1]]]
    empty = surfaces.surface_pairs(coords[:0], c[:0], ids[:0], first.fill_(-1), *args)
    assert (empty == -1).all()
    target = F.one_hot(torch.tensor([2, 2]), 16).float()
    d = ray.mixed_depth(target, out)
    assert d[0, 2] == d[0, 8] == .5
    torch.testing.assert_close(d[1], target[1])
    torch.testing.assert_close(d.sum(1), torch.ones(2))


@pytest.mark.parametrize('assign', [ray.couple, ray.ordered_split])
def test_endpoint_swapping_and_geometry_have_distinct_supervision(assign):
    volume = torch.zeros(1, 4, 1, 1, 18, requires_grad=True)
    seg = torch.zeros(1, 17, 1, 1, requires_grad=True)
    d = torch.full((1, 2, 1, 1), .5)
    order = torch.zeros_like(seg, requires_grad=True)
    y = torch.tensor([[[[7]]]])
    idx = torch.zeros_like(y)
    pairs = torch.tensor([[[[[0, 1, 11, 1]]]]])
    free = torch.tensor([[[[[2, -1, -1]]]]])
    def score():
        assignment = assign(d, seg.softmax(1), order)
        near, far = [ray.conditional_logits(seg, assignment, i) for i in pairs.unbind(-1)[:2]]
        return ray.boundary_objective(near, far, volume, y, idx, pairs, free)
    loss, counts = score()
    assert counts['surface_pairs'] == counts['free_pairs'] == 1
    loss.backward()
    assert order.grad[0, 7] > 0 and order.grad[0, 11] < 0
    assert volume.grad[0, 0, 0, 0, 7] < 0 and volume.grad[0, 1, 0, 0, 11] < 0
    assert volume.grad[0, 2, 0, 0, 7] > 0 and volume.grad[0, 2, 0, 0, 17] < 0
    assert not volume.grad[0, 3].any()
    with torch.no_grad():
        order.sub_(order.grad)
        volume.sub_(volume.grad)
        after, counts = score()
        assert after < loss and counts['ray_order_correct'] == counts['voxel_order_correct'] == 1
        y.fill_(255)
        pairs.fill_(-1)
        assert score()[0] == 0


def test_gradient_projection_is_local_deduplicated_and_future_only():
    volume = torch.zeros(2, 3, 1, 1, 18)
    volume[..., 7] = 2
    volume.requires_grad_()
    ids = torch.tensor([[0, 0, 1, 2], [0, -1, 1, 2]])
    labels = torch.full_like(ids, 7)
    visible = torch.ones(2, 3, 1, 1, dtype=torch.bool)
    visible[:, 1] = False
    gt = torch.full_like(visible, 7, dtype=torch.long)
    gt[1, 0] = 4
    image = torch.zeros(2, 17, 1, 4)
    image[:, 7] = 2
    image[1, 7, 0, 3] = 0
    audit = {}
    x, count = ray.forecast_source(volume, image, labels, ids, gt, visible, audit)
    assert count == 2
    motion = torch.tensor(3., requires_grad=True)
    future = (x[..., 7] - x[..., 17]) * motion
    future[0, 2] *= -1
    loss = future.sum() - volume[..., 7].sum()
    loss.backward()
    assert motion.grad == 8 and audit['conflicts'] == 1
    assert volume.grad[0, :, 0, 0, 7].tolist() == [-1, 2, -4]
    assert volume.grad[0, :, 0, 0, 17].tolist() == [0, -3, 3]
    assert (volume.grad[1, :, 0, 0, 7] == 2).all()


@pytest.mark.parametrize('assign', [ray.couple, ray.ordered_split, ray.local_split])
def test_real_bev_pool_factorization_matches_dense_oracle_and_gradients(assign):
    # Execute the project's CPU autograd implementation and the exact neck
    # method. Isolate the CUDA framework imports and mock only sorting.
    op = runpy.run_path(str(PLUGIN/'ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    env = dict(torch=torch, bev_pool_v2=op)
    neck = PLUGIN/'models/necks/view_transformer.py'
    fn = next(n for n in ast.walk(ast.parse(neck.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == 'voxel_pooling_v2')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(neck), 'exec'), env)
    indices = torch.arange(4)
    module = SimpleNamespace(grid_size=[2, 1, 1], collapse_z=True,
                             voxel_pooling_prepare_v2=lambda _: (
                                 torch.tensor([0, 0, 1, 1]), indices, indices % 2, None, None))
    p = torch.tensor([[[[.7, .3]], [[.3, .7]]]], requires_grad=True)
    q = torch.randn(1, 17, 1, 2).softmax(1).requires_grad_()
    order = torch.randn_like(q, requires_grad=True)
    feat = torch.cat([torch.ones(1, 3, 1, 2), q], 1)
    sources = (p, q) if assign == ray.local_split else (p, q, order)
    assoc = assign(*sources)
    out = env['voxel_pooling_v2'](module, None, p[:, None], feat[:, None], assoc)
    expected = (p[:, :, None] * q[:, None] *
                (1 + assoc.rank[:, :, None] * assoc.tilt[:, None])).sum(-1).permute(0, 2, 3, 1)
    torch.testing.assert_close(out[:, 3:], expected)
    torch.testing.assert_close(out[:, :3], torch.ones_like(out[:, :3]))
    for actual, oracle in zip(torch.autograd.grad(out[:, 3:].square().sum(), sources, retain_graph=True),
                              torch.autograd.grad(expected.square().sum(), sources)):
        torch.testing.assert_close(actual, oracle)


@pytest.mark.parametrize('mode', ['signed', 'front', 'distance'])
def test_passage_matches_dense_joint_before_pool_and_in_backward(monkeypatch, mode):
    import sys
    monkeypatch.setitem(sys.modules, '_pass.models.model_utils.ray_coupling', ray)
    op = runpy.run_path(str(PLUGIN/'ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    env = dict(torch=torch, bev_pool_v2=op, __package__='_pass.models.necks')
    path = PLUGIN/'models/necks/view_transformer.py'
    fn = next(n for n in ast.walk(ast.parse(path.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == 'voxel_pooling_v2')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
    torch.manual_seed(522)
    p = torch.randn(2, 7, 1, 2).softmax(1).requires_grad_()
    q = torch.randn(2, 17, 1, 2).softmax(1).requires_grad_()
    assoc = ray.local_split(p, q)
    # Two cameras and two pixels per bin, with all four sharing each cell.
    idx = torch.arange(28).view(2, 7, 2).transpose(0, 1).reshape(-1)
    module = SimpleNamespace(grid_size=[7, 1, 1], collapse_z=True,
                             voxel_pooling_prepare_v2=lambda _: (
                                 torch.arange(7).repeat_interleave(4), idx,
                                 idx // 14 * 2 + idx % 2, None, None))
    feat = torch.cat((torch.ones_like(q[:, :2]), q), 1)
    inputs = (module, None, p[None], feat[None], assoc)
    pool = env['voxel_pooling_v2']
    out = pool(*inputs, passage=mode)
    torch.testing.assert_close(out[:, :19], pool(*inputs))
    joint = p[:, :, None] * q[:, None]
    mass = torch.stack([joint[:, i+1:i+5].sum((0, 1, 3, 4)) for i in range(7)], 1)
    if mode != 'front':
        mass -= torch.stack([joint[:, max(0, i-4):i].sum((0, 1, 3, 4)) for i in range(7)], 1)
    rest = mass[1:] if mode != 'distance' else torch.zeros_like(mass[1:])
    expected = torch.cat((mass.sum(0, keepdim=True), rest), 0) / 4
    code = out[0, 19:, 0]
    torch.testing.assert_close(code, expected)
    assert code[0, 0] > 0
    if mode == 'front':
        assert code[:, -1].count_nonzero() == 0
    else:
        assert code[0, -1] < 0
    for a, b in zip(torch.autograd.grad(code.square().sum(), (p, q), retain_graph=True),
                    torch.autograd.grad(expected.square().sum(), (p, q))):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)
    module.voxel_pooling_prepare_v2 = lambda _: (None,)*5
    empty = pool(*inputs, passage=mode)
    assert empty.shape == out.shape and not empty.any()


def test_next_variants_route_real_view_transform_without_changing_front_prior(monkeypatch):
    import sys
    configs = PLUGIN.parent / 'configs/priorocc'
    def load_view(path):
        cfg = runpy.run_path(str(path))
        vt = {} if path.name == 'priorocc-r50.py' else load_view(path.parent / cfg['_base_'][0])
        for key, value in cfg['model'].get('img_view_transformer', {}).items():
            if key == 'depthnet_cfg':
                vt.setdefault(key, {}).update(value)
            else:
                vt[key] = value
        return vt

    monkeypatch.setitem(sys.modules, '_split.models.model_utils.ray_coupling', ray)
    env = dict(torch=torch, __package__='_split.models.necks')
    path = PLUGIN / 'models/necks/view_transformer.py'
    fn = next(n for n in ast.walk(ast.parse(path.read_text()))
              if isinstance(n, ast.FunctionDef) and n.name == 'view_transform_core')
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), env)
    depth = torch.full((1, 2, 1, 1), .5)
    feat = torch.zeros(1, 18, 1, 1)
    feat[:, [8, 12]] = .5
    score = torch.zeros_like(feat[:, 1:])
    score[:, 7], score[:, 11] = -10., 10.
    for suffix in ('', '-split', '-no-sgdm', '-split-no-sgdm', '-local', '-subcell',
                   '-ordered', '-directional'):
        vt = load_view(configs / f'priorocc-4d-next{suffix}.py')
        net = vt['depthnet_cfg']
        assert net['use_semantic_depth_prior'] and not net['use_bidirectional_sgdm']
        assert net['use_semantic_gating'] == ('no-sgdm' not in suffix)
        module = SimpleNamespace(D=2, accelerate=False, out_channels=1,
                                 semantic_split=vt.get('semantic_split', False),
                                 get_ego_coor=lambda: torch.zeros(1, 1, 2, 1, 1, 3),
                                 voxel_pooling_v2=lambda xyz, p, x, a, passage: None)
        local = vt.get('order_from_prior', False)
        assert local == (suffix in ('-local', '-subcell', '-ordered', '-directional'))
        module.ownership = vt.get('ownership')
        if suffix in ('-ordered', '-directional'):
            assert module.ownership == suffix[1:]
        subcell = vt.get('subcell', False)
        assert subcell == (suffix in ('-subcell', '-ordered', '-directional'))
        _, p, _, a = env['view_transform_core'](
            module, [feat[:, None]], depth, feat, ray_order=None if local else lambda x: score,
            order_from_prior=local, subcell=subcell)
        assert torch.equal(p, depth)
        prob = .5 * (1 + a.rank[:, 0] * a.tilt[:, 7])
        # A single pixel supplies no adjacent evidence for local order.
        expected = .5 if local else (.909009 if 'split' in suffix else .75)
        assert prob.item() == pytest.approx(expected, abs=1e-6)


def test_3d_confusion_separates_geometry_from_wrong_class():
    import numpy as np
    report = runpy.run_path(str(PLUGIN.parents[1] / 'tools/eval/check_4d.py'))['current_report']
    cm = np.zeros((18, 18), dtype=np.int64)
    cm[7, 7], cm[7, 2], cm[7, 17], cm[17, 7], cm[17, 17] = 4, 1, 2, 3, 100
    r = report(cm)
    assert (r['binary_iou'], r['class_accuracy_at_hits']) == (50., 80.)
    assert (r['missed_occupied'], r['false_occupied'], r['wrong_class']) == (2, 3, 1)
    assert r['pedestrian'] == dict(iou=40., precision=400./7, recall=400./7, tp=4, fp=3, fn=3,
                                   from_free=3, to_free=2)
    assert report(cm * 0)['pedestrian']['precision'] is None
    assert r['miou'] == 20. and r['static6'] is None
    assert report(cm * 0)['binary_iou'] is None


def test_pedestrians_by_radius_ignore_masked_and_invalid_voxels():
    import numpy as np
    ranges = runpy.run_path(str(PLUGIN.parents[1] / 'tools/eval/check_4d.py'))['pedestrian_ranges']
    truth = np.full((200, 200, 1), 17, dtype=np.uint8)
    seen = np.ones_like(truth)
    pred = truth.copy()
    truth[[100, 150, 195], 100, 0] = 7
    pred[[100, 175, 195, 198], 100, 0] = 7
    seen[195, 100, 0] = 0
    truth[198, 100, 0] = 255
    h = ranges(truth, seen, pred)
    assert h.sum() == 3
    assert h[0, 7, 7] == h[1, 7, 17] == h[2, 17, 7] == 1


def test_interfaces_use_both_sides_once_and_never_cross_unknown_or_wrap():
    import numpy as np
    metric = runpy.run_path(str(PLUGIN.parents[1] / 'tools/eval/check_4d.py'))['interface_histograms']
    gt = np.array([7, 7, 11, 7, 17, 255, 4, 17, 17])[:, None, None]
    mask = np.ones_like(gt, dtype=bool)
    mask[6] = False
    out = gt.copy()
    out[3] = 17
    semantic, occupancy = metric(gt, mask, out)
    assert semantic.sum() == 3 and semantic[7, 17] == 1 and semantic[11, 11] == 1
    assert occupancy.sum() == 2 and occupancy[7, 17] == occupancy[17, 17] == 1


def test_training_data_patches_are_private_to_next(monkeypatch):
    import sys
    path = PLUGIN / 'datasets/nuscenes_4d_forecast_dataset.py'
    class Parent:
        def __init__(self, **kwargs):
            self.pipeline = kwargs['pipeline']
    monkeypatch.setitem(sys.modules, 'mmdet3d.datasets.builder', SimpleNamespace(
        DATASETS=SimpleNamespace(register_module=lambda:lambda x:x)))
    monkeypatch.setitem(sys.modules, '_data.datasets.nuscenes_dataset_occ',
                        SimpleNamespace(NuScenesDatasetOccpancy=Parent))
    monkeypatch.setitem(sys.modules, '_data.core.evaluation.occ_metrics',
                        SimpleNamespace(Metric_mIoU=None))
    ds = runpy.run_path(str(path), run_name='_data.datasets.forecast')['NuScenes4DOccForecastDataset']
    base = runpy.run_path(str(PLUGIN.parent/'configs/priorocc/priorocc-4d-r50-lite.py'))
    pipeline = base['train_pipeline']
    obj = ds(pipeline=pipeline, paired_surfaces=True)
    assert 'gt_surface_pairs' in obj.pipeline[-1]['keys']
    assert 'gt_free_index' in obj.pipeline[-1]['keys']
    assert 'gt_surface_pairs' not in pipeline[-1]['keys']
    assert [p.get('paired_surfaces') for p in obj.pipeline if p['type']=='PointToMultiViewDepth'] == [True]
    cfg = runpy.run_path(str(PLUGIN.parent/'configs/priorocc/priorocc-4d-next-links.py'))
    assert cfg['_base_'] == ['./priorocc-4d-next-returns.py']
    links = ds(pipeline=pipeline, paired_surfaces=True, **cfg['data']['train'])
    assert 'gt_pixel_links' in links.pipeline[-1]['keys']
    assert 'gt_pixel_links' not in obj.pipeline[-1]['keys']
    assert 'gt_pixel_links' not in pipeline[-1]['keys']
    assert [p.get('pixel_links') for p in links.pipeline if p['type']=='PointToMultiViewDepth'] == [True]


@pytest.mark.parametrize('assign', [ray.couple, ray.ordered_split])
def test_same_3d_inputs_can_be_reclassified_without_mass_changes(assign):
    # Two camera pixels occupy one XY column. Swap only their conditional
    # ordering and verify that XYZ receives the same correction as BEV.
    contrast = runpy.run_path(str(PLUGIN/'models/model_utils/voxel_contrast.py'))['height_contrast']
    pts = torch.zeros(1, 1, 4, 1, 1, 3)
    pts[0, 0, :, 0, 0, 2] = torch.tensor([.5, 1.5, 2.5, 3.5])
    grid = dict(x=[-1.,1.,2.], y=[-1.,1.,2.], z=[0.,4.,4.])
    p = torch.tensor([.5, .5, 0, 0]).view(1,4,1,1)
    q = torch.zeros(1,17,1,1)
    q[0, [7,11]] = .5
    order = torch.zeros_like(q)
    order[:, 7], order[:, 11] = -2., 2.
    _, values = contrast(pts, p, q, q, grid, 4, assign(p, q, order))
    assert values[0, 7] > 0 > values[1, 7] and values[1, 11] > 0 > values[0, 11]
    assert not values[2:].any()


@pytest.mark.parametrize('control', ['reverse', 'off', 'shift', 'local', 'subcell', 'center', 'flat',
                                     'reg-off', 'reg-spatial', 'pass-off', 'pass-distance', 'pass-front'])
def test_3d_eval_reads_original_val_without_future_metadata(tmp_path, monkeypatch, control):
    """Run the real evaluation loop with one fake data item and network."""
    import json
    import sys
    import numpy as np
    from types import ModuleType

    root = PLUGIN.parents[1]
    t = np.arange(18, dtype=np.uint8).reshape(3, 3, 2)
    np.savez(tmp_path/'labels.npz', semantics=t, mask_camera=np.ones_like(t),
             mask_lidar=np.ones_like(t))
    class Data:
        metadata = {}
        data_infos = [dict(token='frame', scene_token='drive', occ_path=str(tmp_path))]
        def __len__(self):
            return 1
    class Spec(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    cfg = Spec(model=Spec(type='PriorOcc4DNext'), data=Spec(test=Spec(
        ann_file='data/example_val_forecast_2s.pkl')))
    placed = control == 'center'
    using_local = control in ('subcell', 'center')
    cfg.model.img_view_transformer = Spec(order_from_prior=using_local, subcell=placed)
    audit = control != 'flat' and not control.startswith('pass-')
    cfg.model.use_height_contrast = audit
    if control.startswith('pass-'):
        cfg.model.passage = 'signed'
    if control.startswith('reg-'):
        cfg.model.prior_registration = 'adaptive'
    def dataset(spec):
        assert spec.ann_file.endswith('example_val.pkl')
        assert not spec.filter_invalid_forecast and not spec.expected_horizons
        assert cfg.model.current_only
        return Data()
    gate = torch.nn.Bilinear(4, 4, 1)
    depth_net = Spec(use_semantic_gating=True, use_bidirectional_sgdm=False, semantic_gating=gate)
    class Net(torch.nn.Module):
        img_view_transformer = Spec(depth_net=depth_net, order_from_prior=using_local, subcell=placed)
        semantic_injector = Spec(spatial_prior=True)
        prior_registration = cfg.model.get('prior_registration')
        def cuda(self):
            return self
        def forward(self, voxel_audit=False, **kwargs):
            assert voxel_audit == audit
            if control.startswith('pass-'):
                assert self.passage == (None if control == 'pass-off' else control[5:])
            assert self.semantic_injector.spatial_prior == (control != 'flat')
            assert self.prior_registration == ('spatial' if control == 'reg-spatial' else None)
            assert self.img_view_transformer.order_from_prior == (using_local or control == 'local')
            assert self.img_view_transformer.subcell == (control == 'subcell')
            assert depth_net.use_semantic_gating == (control != 'off')
            x = torch.ones(1, 4)
            sem = torch.arange(4.).reshape_as(x)
            captured = []
            gate.register_forward_pre_hook(lambda m, inputs: captured.append(inputs))
            gate(x, sem)
            assert torch.equal(captured[0][0], x)
            assert torch.equal(captured[0][1], sem.roll(2, -1) if control == 'shift' else sem)
            assert sem.tolist() == [[0., 1., 2., 3.]]
            return dict(occ_current=[t], voxel_off=[t], voxel_swap=[t], occ_future=[])
    def stub(name, **keys):
        m = ModuleType(name)
        m.__dict__.update(keys)
        monkeypatch.setitem(sys.modules, name, m)
    metric_path = PLUGIN/'core/evaluation/occ_metrics.py'
    cls = next(m for m in ast.parse(metric_path.read_text()).body
               if isinstance(m, ast.ClassDef) and m.name=='Metric_mIoU')
    env = dict(np=np)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(metric_path), 'exec'), env)
    stub('projects', __path__=[])
    stub('projects.mmdet3d_plugin', __path__=[])
    stub('projects.mmdet3d_plugin.core.evaluation.occ_metrics', Metric_mIoU=env['Metric_mIoU'])
    stub('projects.mmdet3d_plugin.models.model_utils.image_cache', ImageWindow=None, SemanticBEVWindow=None)
    stub('mmcv', Config=Spec(fromfile=lambda _:cfg))
    stub('mmcv.parallel', MMDataParallel=lambda net,**kw:net, collate=lambda:None)
    stub('mmcv.runner', load_checkpoint=lambda *args, **kwargs:None)
    stub('mmdet3d.models', build_model=lambda *args,**kw:Net())
    stub('mmdet3d.datasets', build_dataset=dataset)
    monkeypatch.setattr(torch.utils.data, 'DataLoader', lambda *args,**kw:[{}])
    report = tmp_path/'3d.json'
    flag = '--sgdm-control' if control in ('off', 'shift') else '--ray-control'
    flags = ['--flat-prior'] if control == 'flat' else ['--voxel-audit', flag, control]
    if control.startswith('reg-'):
        flags = ['--voxel-audit', '--registration-control', control[4:]]
    if control.startswith('pass-'):
        flags = ['--passage-control', control[5:]]
    monkeypatch.setattr(sys, 'argv', ['eval', 'net.pth', '--current-only',
                                     '--surface-metrics', *flags, '--report', str(report)])
    runpy.run_path(str(root/'tools/eval/eval_b_baseline.py'))
    result = json.loads(report.read_text())
    assert result['current_3d']['miou'] == 100. and result['samples'] == 1
    assert result['scene_histograms']['drive'] == result['current_3d']['histogram']
    assert result['horizons_sec'] == []
    assert result['ray_control'] == (control if '--ray-control' in flags else None)
    assert result['flat_prior'] == (control == 'flat')
    assert result['prior_registration'] == ('spatial' if control == 'reg-spatial' else None)
    assert result['height_contrast'] == audit
    if control.startswith('pass-'):
        assert result['passage_control'] == control[5:]
        assert result['passage'] == (None if control == 'pass-off' else control[5:])
    assert result['order_from_prior'] == (using_local or control == 'local')
    assert result['subcell'] == (control == 'subcell')
    assert result['sgdm_control'] == (control if flag == '--sgdm-control' else None)
    assert 'occupied_free_boundary' in result['current_3d']


def test_current_pairing_resamples_scenes_and_rejects_mismatched_reports():
    import numpy as np
    checks = runpy.run_path(str(PLUGIN.parents[1] / 'tools/eval/check_4d.py'))
    paired = checks['paired_current']
    h = np.eye(18, dtype=np.int64) * 9
    def report(hist):
        return dict(current_only=True, anchors='same', samples=4, dataset_size=6,
                    forecast_history=False, scene_histograms={'b': hist, 'a': hist*3},
                    current_3d=checks['current_report'](hist*4))
    wrong = h.copy()
    wrong[7, 7], wrong[7, 17] = 0, 9
    a, b = report(wrong), report(h)
    out = paired(a, b, draws=64)
    assert out['scenes'] == 2 and not out['full']
    np.testing.assert_allclose(out['metrics']['miou']['scene_ci95'], [100/17]*2)
    assert out['metrics']['pedestrian']['delta'] == 100
    assert not out['non_regression']['point_pass']  # partial validation
    assert 'pedestrian_precision' in out['non_regression']['missing']
    partial = wrong.copy()
    partial[7, 7], partial[7, 17] = 1, 8
    old = dict(report(partial), dataset_size=4)
    full = paired(old, dict(b, dataset_size=4), draws=64)
    assert full['non_regression']['robust_pass']
    weaker = h.copy()
    weaker[1, 1], weaker[1, 17] = 8, 1
    bad = paired(old, dict(report(weaker), dataset_size=4), draws=64)
    assert bad['metrics']['miou']['delta'] > 0
    assert bad['non_regression']['dropped'] == ['class_1']
    assert not bad['non_regression']['point_pass']
    zero = h.copy()
    zero[11, 11] = 0
    assert paired(report(zero), report(zero), draws=64)['non_regression']['unsupported'] == [11]
    with pytest.raises(ValueError, match='anchors'):
        paired(a, dict(b, anchors='other'))
    with pytest.raises(ValueError, match='totals'):
        paired(a, dict(b, current_3d=a['current_3d']))
    with pytest.raises(ValueError, match='ground truth'):
        paired(a, report(2*h))
