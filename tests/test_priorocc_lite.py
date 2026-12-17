"""CPU tests for the forecasting math, independent of the CUDA/MMCV build."""
import runpy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin'
Predictor = runpy.run_path(str(ROOT / 'models/model_utils/ego_residual.py'))[
    'EgoResidualPredictor']


def inputs():
    torch.manual_seed(9)
    bev = torch.randn(2, 8, 7, 11, requires_grad=True)
    scores = torch.randn(2, 11, 7, 2, 3, requires_grad=True)
    priors = [torch.rand(2, 3, 7, 11, requires_grad=True) for _ in range(2)]
    past = torch.eye(4).repeat(2, 1, 1)
    return bev, scores, priors, past, past.clone(), torch.eye(3).repeat(2, 1, 1)


def head(**kwargs):
    return Predictor(channels=8, output_channels=6, prior_classes=3,
                     hidden=8, rank=4, **kwargs)


def test_identity_and_budget():
    args = inputs()
    for out in head()(*args):
        torch.testing.assert_close(out, args[1], atol=1e-5, rtol=1e-5)
    assert sum(p.numel() for p in Predictor().parameters()) == 91446


def test_three_horizons_and_augmentation():
    args = inputs()
    _, current, _, _, pose, bda = args
    pose[:, 0, 3] = 0.4
    bda[1, 0, 0] = -1.
    for k, out in enumerate(head()(*args), 1):
        # BEV W maps to occupancy X. Flipping X reverses the translation.
        torch.testing.assert_close(out[0, :-k], current[0, k:])
        torch.testing.assert_close(out[1, k:], current[1, :-k])
        torch.testing.assert_close(out[0, -k:], current[0, -k:])
    for out in head(use_ego=False)(*args):
        torch.testing.assert_close(out, current)


def test_turn_with_translation():
    args = inputs()
    pose = args[4]
    pose[0, :2, :2] = torch.tensor([[0., -1.], [1., 0.]])
    pose[0, 0, 3] = 0.4
    # Three powers of a 90-degree rotation followed by a +X shift.
    for future, (x, y) in zip(head()(*args), [(6, 3), (6, 4), (5, 4)]):
        torch.testing.assert_close(future[0, 5, 3], args[1][0, x, y])


def test_future_gradients_and_prior_ablation():
    args = inputs()
    model = head()
    # Initially only the final predictor conv and the current logits receive
    # gradients. After its first update, both explicit priors must contribute.
    loss = sum(y.square().mean() for y in model(*args))
    loss.backward()
    assert args[1].grad.abs().sum() > 0
    layer = model.trunk[-1]
    assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.abs().sum() > 0
    with torch.no_grad():
        layer.weight.add_(layer.weight.grad, alpha=-0.01)
    outputs = list(model(*args))
    outputs[-1].square().mean().backward()
    for tensor in [args[0], *args[2]]:
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    without = list(model(*args[:2], [torch.zeros_like(x) for x in args[2]], *args[3:]))
    assert not torch.allclose(outputs[-1], without[-1])


def test_change_weights_only_for_observed_mobile_changes():
    weights = runpy.run_path(str(ROOT / 'models/model_utils/ego_residual.py'))[
        'change_weights']
    poses = torch.eye(4).repeat(1, 3, 1, 1)
    inputs = [None, None, poses, None, None, None, torch.eye(3)[None]]
    now = torch.tensor([17, 4, 2, 11, 8, 17]).reshape(1, 6, 1, 1)
    target = torch.tensor([7, 17, 2, 13, 17, 4]).reshape(1, 1, 6, 1, 1)
    mask = torch.ones_like(now)
    mask[:, -1] = 0
    assert weights(inputs, now, mask, target, 0.4, 0.) is None
    actual = weights(inputs, now, mask, target, 0.4, 1.)[0]
    assert actual.flatten().tolist() == [2, 2, 1, 1, 1, 1]
    # The previously vacated car is stationary under a one-cell ego shift.
    poses[:, 0, 0, 3] = 0.4
    target = now.roll(-1, dims=1).unsqueeze(1)
    target[:, :, -1] = 4
    assert weights(inputs, now, mask, target, 0.4, 1.)[0].max() == 1


def test_reuse_checks_pixels_and_recomputes_on_misses():
    window = runpy.run_path(str(ROOT / 'models/model_utils/image_cache.py'))[
        'ImageWindow']()
    class Encoder:
        training = False
        semantic_injector = None
        calls = 0

        def image_encoder(self, img):
            self.calls += 1
            return img * 3, None

    model = Encoder()
    with torch.no_grad():
        for frames in [(2, 1, 0), (3, 2, 1), (4, 3, 9), (20, 19, 18)]:
            for index, value in enumerate(frames):
                image = torch.full((1, 6, 3, 4, 4), float(value))
                x, _ = window.encode(model, image, index)
                assert torch.equal(x, image * 3)
    assert window.hits == 3 and model.calls == 9


def test_fast_lead_car_is_reachable_without_bigger_network():
    # At 10 m/s the ego shift is 25 cells/s. A fixed 12-cell/s residual
    # cannot keep the lead car at the same relative distance.
    model = head()
    args = list(inputs())
    args[0] = torch.randn(2, 8, 8, 160)
    args[1] = torch.randn(2, 160, 8, 2, 3)
    args[2] = [torch.rand(2, 3, 8, 160) for _ in range(2)]
    args[4][:, 0, 3] = 10.
    # Ensure the test covers valid rigid samples, not the outside fallback.
    assert not torch.allclose(next(model(*args))[:, 1], args[1][:, 1])
    with torch.no_grad():
        model.trunk[-1].bias.view(3, -1)[:, 0] = torch.atanh(torch.tensor(-25 / 37))
    for out in model(*args):
        torch.testing.assert_close(out, args[1], atol=2e-4, rtol=1e-5)
