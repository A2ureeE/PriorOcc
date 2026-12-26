"""v10.3 uses the v9.0 RGB inference graph even after PNG supervision."""
import pytest
import torch

from tools.eval import bench_live_prior as live, forecast_paths as paths, predict_priorocc_v8 as deploy


bench = deploy.bench
VARIANTS = ('Real_v103_add', 'Real_v103_fill', 'Real_v103_correct')


def test_rgb_routes_exclude_teacher_but_keep_geometry_and_depth():
    assert tuple(bench.V9_TEACHER) == VARIANTS
    rgb = {name: torch.arange(6) for name in ('s2e', 'K', 'prev2cur', 'lidar_d')}
    # Placeholders deliberately have no tensor API and must not be read.
    train = dict(rgb, segs=object(), layout=object())
    digest = paths.calibration_hash(rgb, model='Real_v90_early')
    for name in ('Real_v90_early', *VARIANTS):
        assert name in paths.SUPPORTED
        assert set(paths.forecast_inputs(train, name)) == set(rgb)
        assert paths.calibration_hash(train, model=name) == digest
        meta = dict(model=name, calibration=digest)
        paths.check_inputs(meta, rgb)
        for key in rgb:
            with pytest.raises(ValueError, match='Calibration'):
                paths.check_inputs(meta, {**rgb, key: rgb[key]+1})
    # Direct priors and older archived variants retain their original scope.
    for name in ('Real_v98_layout', 'Real_v97_supervise'):
        assert paths.forecast_inputs(train, name) is train


@pytest.mark.parametrize('name', VARIANTS)
def test_teacher_and_v90_same_inference_and_alignment(monkeypatch, tmp_path, name):
    checkpoint = tmp_path / (name+'_0.pth')
    assert deploy.student_settings(checkpoint) == (name, True)
    assert deploy.student_settings(checkpoint, False) == (name, False)
    monkeypatch.setattr(bench, 'GRID_CFG', dict(x=(-4.,4.,1.), y=(-4.,4.,1.), z=(-1.,5.4,.4)))
    init = torch.zeros(152, 256, 1, 1), torch.zeros(152)
    torch.manual_seed(39)
    base = bench.RealV7BenchModel('Real_v90_early', *init).eval()
    torch.manual_seed(39)
    candidate = bench.RealV7BenchModel(name, *init).eval()
    assert candidate.net.early_semantics and not candidate.requires_prior
    assert not hasattr(candidate, 'camera_head')
    assert sum(p.numel() for p in candidate.parameters()) == 150111
    torch.testing.assert_close(candidate.state_dict(), base.state_dict(), rtol=0, atol=0)
    x, points = torch.randn(6, 256, 3, 4), torch.rand(6, 88, 3, 4, 3)*3
    with torch.no_grad():
        torch.testing.assert_close(candidate(x, points), base(x, points), rtol=0, atol=0)
    live.check_mode(name, 'rgb', candidate.requires_prior)
    with pytest.raises(ValueError):
        live.check_mode(name, 'online', candidate.requires_prior)
    with pytest.raises(ValueError):
        live.check_mode(name, 'png', True)
    live.check_mode('Real_v98_layout', 'online', True)
