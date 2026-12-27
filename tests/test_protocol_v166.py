"""Graph, mass and deployment invariants for the paired RGB assignment study."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import protocol_v166 as spec, stream_trained_camera as replay

train = spec.views.train


def metadata(name):
    mean, paired = spec.DESIGN[name]
    records = [dict(epoch=i, v166_mean=float(mean), **({'loss_pair': .1} if paired else {}))
               for i in range(1, 7)]
    return dict(mode=name, details={'experiment': 'v166'}, epochs=6, training=records,
                model=train.BASE_MODEL, ego='acceleration', teacher=None, use_history=True,
                temporal_objective='independent')


def blank():
    spatial = SimpleNamespace(variant=train.BASE_MODEL, requires_prior=False, student=True,
                              training=False, height_mode='layers')
    return SimpleNamespace(spatial=spatial, use_history=True, temporal_objective='independent',
                           projector=None)


def test_per_camera_and_per_example_conservation_and_cross_depth_gradients():
    # All views share the same local image cell and all land in the same
    # spatial pillar within a scene. Neither is a permissible grouping key.
    g = torch.Generator().manual_seed(166)
    pixel = torch.arange(24).repeat(2)*704 + 321
    column = pixel//(704*6)*40000 + 3
    q = torch.randn(48, 17, generator=g, dtype=torch.float64).softmax(1).requires_grad_()
    p = torch.rand(48, generator=g, dtype=q.dtype).requires_grad_()
    out = spec.ray_mean(q, p, pixel, 704*24, column, 4*40000)
    expected = (q[:24]*p[:24, None]+q[24:]*p[24:, None])/(p[:24]+p[24:])[:, None]
    torch.testing.assert_close(out, expected.repeat(2, 1))
    torch.testing.assert_close(out.sum(1), torch.ones_like(p))
    dq, dp = torch.autograd.grad(out[13, 2], (q, p))
    assert torch.nonzero(dp).flatten().tolist() == [13, 37]
    assert torch.nonzero(dq).tolist() == [[13, 2], [37, 2]]
    torch.testing.assert_close(dp[[13, 37]], (q[[13, 37], 2]-out[13, 2])/(p[13]+p[37]))


def test_live_gradcheck_including_mass_denominator():
    q = torch.ones(3, 17, dtype=torch.float64).requires_grad_()
    p = torch.tensor([.3, .6, .1], dtype=q.dtype).requires_grad_()
    q = q*torch.tensor([.1, .3, .6])[:, None]
    index = torch.tensor([1, 3, 1])
    assert torch.autograd.gradcheck(lambda x, y: spec.ray_mean(x, y, index, 5, index, 6), (q, p))


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_accumulate_small_live_probabilities_in_float32(dtype):
    q = torch.linspace(.01, .99, 88*17).view(88, 17).softmax(1).to(dtype)
    p = torch.linspace(.0114, .012, 88).to(dtype)
    index = torch.zeros(88, dtype=torch.long)
    actual = spec.ray_mean(q, p, index, 2, index, 1)
    assert actual.dtype == torch.float32
    exact = p.double()@q.double()/p.double().sum()
    torch.testing.assert_close(actual.double(), exact.expand_as(actual), rtol=1.e-6, atol=1.e-7)
    assert spec.ray_mean(q[:0], p[:0], index[:0], 2, index[:0], 1).shape == (0, 17)
    with pytest.raises(ValueError):
        spec.ray_mean(q[:, :-1], p, index, 2, index, 1)


@pytest.mark.parametrize('name', list(spec.ARMS))
def test_matching_orientation_logging_and_pair_derivative(monkeypatch, name):
    mean, paired = spec.DESIGN[name]
    model = spec.Student.__new__(spec.Student)
    torch.nn.Module.__init__(model)
    for k, v in vars(blank()).items():
        setattr(model, k, v)
    model.register_buffer('weights', torch.ones(18))
    z = torch.ones(1, requires_grad=True)
    base = train.ar.core.CameraStudentCore
    masks = []

    def losses(self):
        masks.append(self.active_mask.clone())
        return {'loss_occ': 2.*z[0], 'loss_pair': .2*z[0]}

    def forward(self, **_):
        return self._losses()

    monkeypatch.setattr(base, '_losses', losses)
    monkeypatch.setattr(base, 'forward', forward)
    model.configure(name, 1)
    tokens = ['a', 'b', 'c', 'd']
    for visit in range(6):
        record = model.train_step(dict(token=tokens))
        got, = torch.autograd.grad(record['loss'], z)
        assert got.item() == pytest.approx(2.+.2*paired)
        assert record['num_samples'] == 4
        assert record['log_vars']['v166_mean'] == float(mean)
        assert ('loss_pair' in record['log_vars']) == paired
        assert masks[-1].tolist() == [spec.views.orientation(t, c, 1, visit)
                                    for t in tokens for c in range(6)]
        assert model.active_mask is None
    rule = getattr(model.spatial, 'live_transform', None)
    assert rule is (spec.ray_mean if mean else None)
    model.spatial.live_transform = lambda *_: None
    with pytest.raises(ValueError, match='changed'):
        model.train_step(dict(token=tokens))


@pytest.mark.parametrize('name', list(spec.ARMS))
def test_batch_and_stream_restore_the_trained_lift(monkeypatch, tmp_path, name):
    meta = metadata(name)
    path = tmp_path/'student.pt'
    torch.save(dict(v=torch.ones(1)), path)
    meta['sha256'] = train.digest(path)

    class StandIn:
        def __init__(self, *args, **kwargs):
            self.__dict__.update(vars(blank()))
            self.loaded = False

        def load_state_dict(self, state, *, strict):
            assert strict and torch.equal(state['v'], torch.ones(1))
            self.loaded = True

        def cuda(self):
            return self

        def eval(self):
            assert self.loaded
            return self

        def __call__(self, **batch):
            assert batch['return_loss'] is False
            verify(self)
            return [dict(occ_current=np.zeros((1, 1, 1)), occ_future=np.zeros((4, 1, 1, 1)),
                         sample_token='a')]

    def verify(model):
        rule = getattr(model.spatial, 'live_transform', None)
        assert rule is (spec.ray_mean if spec.DESIGN[name][0] else None)

    monkeypatch.setattr(train.ar.core, 'CameraStudentCore', StandIn)
    verify(replay.load_core(path, meta))
    test = SimpleNamespace(split='test', foreground=None, ids=[1],
                           batch=lambda ids: dict.fromkeys(train.ar.adapter.INPUT_KEYS))
    assert next(train.predictions(path, meta, test))[1] == 'a'
    meta['mode'] = next(m for m in spec.ARMS if m != name)
    with pytest.raises(ValueError, match='disagree'):
        replay.load_core(path, meta)
    with pytest.raises(ValueError, match='disagree'):
        next(train.predictions(path, meta, test))


def test_invalid_restore_and_unaffected_reference():
    assert spec.ARMS == {'raymean': 6, 'nopair': 6, 'mean_nopair': 6}
    original = blank()
    train.restore_inference(original, dict(mode='reflect', details={'experiment': 'v150'}))
    assert not hasattr(original.spatial, 'live_transform')
    for wrong in (dict(details=None), dict(mode='reflect'), dict(teacher='extra'),
                  dict(temporal_objective='winner'), dict(epochs=3), dict(training=[])):
        with pytest.raises(ValueError):
            train.restore_inference(blank(), {**metadata('raymean'), **wrong})
    contaminated = blank()
    contaminated.projector = object()
    with pytest.raises(ValueError):
        train.restore_inference(contaminated, metadata('raymean'))


def test_unsupported_fused_lift_fails_closed():
    pytest.importorskip('triton')
    from tools.eval.lift_inference_v152 import FusedSpatial
    model = blank()
    train.restore_inference(model, metadata('raymean'))
    with pytest.raises(ValueError):
        FusedSpatial(model.spatial)
