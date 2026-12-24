"""Exercise the actual shell entry points without access to a GPU or data."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def launch(tmp_path):
    tools = tmp_path / 'tools'
    tools.mkdir()
    for name in ('full', 'next'):
        shutil.copy(ROOT / f'tools/run_4d_{name}.sh', tools)
    fake = tmp_path / 'python_stub'
    fake.write_text("""#!/usr/bin/env bash
echo "$@"
if [[ "$1" == tools/check_4d_next.py && -n "$REJECT" ]]; then exit 9; fi
if [[ "$1" == tools/train.py && "$2" == *final-p1.py ]]; then echo ok > "$WORK_DIR/epoch_8.pth"; fi
""")
    fake.chmod(0o755)
    (tmp_path / 'init.pth').write_bytes(b'ok')
    wd = tmp_path / 'work'
    wd.mkdir()
    data = tmp_path / 'data/nuscenes'
    data.mkdir(parents=True)
    for split in ('train', 'val'):
        for suffix in ('', '_2s'):
            (data / f'bevdetv2-nuscenes_infos_{split}_forecast{suffix}.pkl').write_bytes(b'ok')

    def run(*args, name='next', reject='', expected=0):
        env = dict(os.environ, PYTHON=str(fake), INIT='init.pth', WORK_DIR='work', REJECT=reject)
        result = subprocess.run(['bash', str(tools / f'run_4d_{name}.sh'), *args],
                                capture_output=True, text=True, env=env)
        assert result.returncode == expected, result.stderr
        return result.stdout
    return run


def test_pool_profile_modes_run_matching_checkpoints(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    monkeypatch.setenv('NEXT_VARIANT', 'base')
    launch('3d-pool-joint', '8', 'init.pth', expected=1)
    monkeypatch.setenv('NEXT_VARIANT', 'balanced')
    for task in ('3d', 'eval'):
        for mode in ('dense', 'compact', 'joint', 'bounded'):
            out = launch(f'{task}-pool-{mode}', '8', 'init.pth')
            assert f'--pool-policy {mode} --profile --warmup 0' in out
            assert ('--current-only' in out) == (task == '3d')
            assert f'init_{task}-pool-{mode}_8.json' in out
            assert '--voxel-audit' not in out
    assert '--warmup 0' not in launch('3d-pool-compact', '0', 'init.pth')


def test_ground_comparisons_use_intact_balanced_model(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    monkeypatch.setenv('NEXT_VARIANT', 'base')
    launch('3d-ground-along', '8', 'init.pth', expected=1)
    monkeypatch.setenv('NEXT_VARIANT', 'balanced')
    for task in ('3d', 'eval'):
        for policy in ('base', 'along', 'across', 'local', 'context', 'reverse'):
            out = launch(f'{task}-ground-{policy}', '8', 'init.pth')
            assert f'--ground-policy {policy} --profile --warmup 0' in out
            assert ('--current-only' in out) == (task == '3d')
            assert f'init_{task}-ground-{policy}_8.json' in out
            assert '--voxel-audit' not in out
    assert '--warmup 0' not in launch('3d-ground-along', '0', 'init.pth')


def test_next_launch_once_and_fail_before_training(launch, tmp_path):
    assert 'tools/train.py' not in launch()
    assert 'tools/train.py' not in launch('train', reject='1', expected=9)
    out = launch('train')
    assert out.count('tools/train.py') == out.count('tools/check_4d_next.py') == 1
    assert 'priorocc-4d-next.py' in out and 'load_from=init.pth' in out
    folder = tmp_path / 'work'
    (folder / 'epoch_2.pth').write_bytes(b'ok')
    launch('train', expected=1)
    launch('resume', expected=1)
    (folder / 'epoch_2_ema.pth').write_bytes(b'ok')
    out = launch('resume')
    assert '--resume-from work/epoch_2.pth' in out
    assert 'custom_hooks.0.resume=work/epoch_2_ema.pth' in out
    out = launch('eval', '6', 'work/epoch_2_ema.pth')
    assert '--limit 6' in out and '--forecast-history' in out
    assert 'tools/train.py' not in out
    launch('eval', '-1', expected=1)
    for ext in ('.pth', '_ema.pth'):
        (folder / ('epoch_3' + ext)).write_bytes(b'ok')
    launch('resume', expected=1)
    assert 'work/epoch_3_ema.pth' in launch('eval')
    assert '--voxel-audit' in launch('eval')
    launch('3d', expected=1)
    (tmp_path / 'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    out = launch('3d')
    assert '--current-only' in out and '--forecast-history' not in out
    assert '--ray-control independent' in launch('3d-independent')
    assert '--ray-control reverse' in launch('3d-reverse')
    comparison = launch('vru', '200')
    assert '--legacy-on-2s' in comparison and '--vru ' in comparison
    assert comparison.count('eval_b_baseline.py') == 2 and 'train.py' not in comparison
    assert '--verify-reuse' in launch('verify')
    assert '--reuse --profile' in launch('stream')
    assert '--voxel-control off' in launch('voxel-off', '50')
    assert '--voxel-control swap' in launch('voxel-swap', '50')


def test_single_variant_and_sgdm_interventions(launch, tmp_path, monkeypatch):
    (tmp_path / 'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    for variant in ('split', 'no-sgdm', 'split-no-sgdm', 'local', 'subcell', 'subcell-lean', 'register'):
        monkeypatch.setenv('NEXT_VARIANT', variant)
        out = launch('train')
        assert out.count('tools/train.py') == 1
        assert out.count(f'priorocc-4d-next-{variant}.py') == 2
        if 'no-sgdm' in variant:
            launch('3d-sgdm-off', '8', 'init.pth', expected=1)
    monkeypatch.setenv('NEXT_VARIANT', 'split')
    assert '--ray-control local' in launch('3d-local', '8', 'init.pth')
    monkeypatch.setenv('NEXT_VARIANT', 'local')
    assert '--ray-control subcell' in launch('3d-subcell', '8', 'init.pth')
    monkeypatch.setenv('NEXT_VARIANT', 'subcell')
    assert '--ray-control center' in launch('3d-center', '8', 'init.pth')
    for mode in ('3d', 'eval'):
        for test in ('shift', 'off'):
            out = launch(f'{mode}-sgdm-{test}', '8', 'init.pth')
            assert f'--sgdm-control {test}' in out and '--ray-control' not in out
            assert '--shift-prior' not in out and '--no-direct-prior' not in out
            assert ('--current-only' in out) == (mode == '3d')
            assert f'init_{mode}-sgdm-{test}_8.json' in out
    monkeypatch.setenv('NEXT_VARIANT', 'subcell-lean')
    for mode in ('3d', 'eval'):
        for policy in ('scene', 'local'):
            out = launch(f'{mode}-recover-{policy}', '8', 'init.pth')
            assert f'--prior-recovery {policy}' in out
            assert ('--current-only' in out) == (mode == '3d')
            assert f'init_{mode}-recover-{policy}_8.json' in out
        assert '--prior-recovery' not in launch(mode, '8', 'init.pth')
    monkeypatch.setenv('NEXT_VARIANT', 'balanced')
    for mode in ('3d', 'eval'):
        assert '--prior-recovery source' in launch(f'{mode}-recover-source', '8', 'init.pth')
    monkeypatch.setenv('NEXT_VARIANT', 'subcell-lean')
    for mode in ('3d', '3d-center', '3d-independent', 'eval', '3d-flat-prior', 'eval-flat-prior'):
        out = launch(mode, '8', 'init.pth')
        assert '--voxel-audit' not in out
        assert ('--flat-prior' in out) == mode.endswith('-flat-prior')
        assert '--surface-metrics' in out and 'priorocc-4d-next-subcell-lean.py' in out
    for mode in ('voxel-off', 'voxel-swap'):
        launch(mode, '8', 'init.pth', expected=1)
    launch('3d-reg-off', '8', 'init.pth', expected=1)
    monkeypatch.setenv('NEXT_VARIANT', 'register')
    for mode in ('3d-reg-off', '3d-reg-align', '3d-reg-sharpen', '3d-reg-spatial',
                 '3d-reg-regional', 'eval-reg-off'):
        out = launch(mode, '8', 'init.pth')
        assert '--registration-control ' + mode.split('-')[-1] in out
        assert '--voxel-audit' in out and 'priorocc-4d-next-register.py' in out
        assert ('--current-only' in out) == mode.startswith('3d')
    monkeypatch.setenv('NEXT_VARIANT', 'typo')
    launch('train', expected=1)
    for target in ('returns', 'regions', 'links', 'links-uniform'):
        monkeypatch.setenv('NEXT_VARIANT', target)
        assert launch('train').count(f'priorocc-4d-next-{target}.py') == 2
        assert '--voxel-audit' not in launch('3d', '8', 'init.pth')
        assert '--passage-control off' in launch('eval-pass-off', '8', 'init.pth')


def test_full_launch_uses_separate_legacy_configs_and_indices(launch, tmp_path):
    for f in (tmp_path / 'data/nuscenes').glob('*_2s.pkl'):
        f.unlink()
    launch('prepare', name='full')
    out = launch('train', name='full')
    assert out.count('tools/train.py') == 2
    assert 'final-p1.py' in out and 'final-p1-depth.py' in out
    assert '--resume-from work/epoch_8.pth' in out
    assert 'runner.max_epochs=8' in out and 'runner.max_epochs=10' in out
    launch('train', name='full', expected=1)
    assert launch('resume', name='full').count('tools/train.py') == 1
    assert '--forecast-history' not in launch('eval', '1', 'init.pth', name='full')
    launch('train', expected=1)


def test_preflight_only_allows_missing_predictor_for_warm_start(tmp_path):
    import runpy
    import torch

    load = runpy.run_path(str(ROOT / 'tools/check_4d_next.py'))['load_weights']
    model = torch.nn.Module()
    model.encoder = torch.nn.Linear(2, 3)
    model.forecaster = torch.nn.Linear(3, 4)
    weights = {'module.' + k: v for k, v in model.state_dict().items()
               if not k.startswith('forecaster.')}
    ckpt = tmp_path / 'init.pth'
    torch.save(dict(state_dict=weights), ckpt)
    load(model, ckpt, False)
    with pytest.raises(ValueError):
        load(model, ckpt, True)
    del weights['module.encoder.bias']
    torch.save(dict(state_dict=weights), ckpt)
    with pytest.raises(ValueError):
        load(model, ckpt, False)
    torch.save(dict(state_dict=model.state_dict(), optimizer={}), ckpt)
    load(model, ckpt, True)


def test_real_preflight_checks_gradients_and_never_steps_weights():
    import runpy
    import torch

    check = runpy.run_path(str(ROOT / 'tools/check_4d_next.py'))['check_batch']

    class MiniBatch(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.module = torch.nn.Module()
            self.module.forecaster = torch.nn.Module()
            self.module.forecaster.trunk = torch.nn.Sequential(torch.nn.Linear(2, 4))

        def train_step(self, batch, optimizer):
            assert optimizer is None
            stats = dict(surface_coverage=.1, match_mass=1, forecast_metres=1)
            for t in (.5, 1, 1.5, 2):
                stats[f'loss_occ_future_{t}s'] = stats[f'loss_prior_{t}s'] = 1.
            return dict(loss=self.module.forecaster.trunk(batch).sum(), log_vars=stats)

    model = MiniBatch()
    old = model.module.forecaster.trunk[-1].weight.detach().clone()
    check(model, torch.ones(1, 2))
    torch.testing.assert_close(model.module.forecaster.trunk[-1].weight, old)
    model.zero_grad()
    with pytest.raises(RuntimeError, match='Disconnected'):
        check(model, torch.zeros(1, 2))
    with pytest.raises(FloatingPointError):
        check(model, torch.full((1, 2), float('nan')))
    model.zero_grad()
    model.module.transport = torch.nn.Linear(2, 1)
    with pytest.raises(RuntimeError, match='Disconnected semantic parameter'):
        check(model, torch.ones(1, 2))


def test_same_xyz_ownership_controls(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    for variant in ('ordered', 'directional'):
        monkeypatch.setenv('NEXT_VARIANT', variant)
        for mode in ('ordered', 'directional', 'reverse', 'independent'):
            out = launch('3d-'+mode, '8', 'init.pth')
            assert f'--ray-control {mode}' in out
            assert f'priorocc-4d-next-{variant}.py' in out
            assert '--current-only' in out and '--voxel-audit' not in out
        assert '--voxel-audit' not in launch('eval', '8', 'init.pth')
    monkeypatch.setenv('NEXT_VARIANT', 'balanced')
    launch('3d-ordered', '8', 'init.pth', expected=1)


def test_ground_lift_uses_directional_evaluation_without_voxel_audit(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    monkeypatch.setenv('NEXT_VARIANT', 'ground-lift')
    assert 'priorocc-4d-next-ground-lift.py' in launch('check')
    for task in ('3d', 'eval', 'verify', 'stream', '3d-flat-prior'):
        out = launch(task, '8', 'init.pth')
        assert 'priorocc-4d-next-ground-lift.py' in out
        assert '--voxel-audit' not in out
        assert ('--current-only' in out) == task.startswith('3d')
    launch('3d-recover-local', '8', 'init.pth', expected=1)
    launch('voxel-swap', '8', 'init.pth', expected=1)


def test_depth_rows_controls_use_one_checkpoint(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    monkeypatch.setenv('NEXT_VARIANT', 'ground-lift')
    launch('3d-rows-flip', '8', 'init.pth', expected=1)
    monkeypatch.setenv('NEXT_VARIANT', 'depth-rows')
    for task in ('3d', 'eval'):
        for control in ('flat', 'flip'):
            out = launch(f'{task}-rows-{control}', '8', 'init.pth')
            assert 'priorocc-4d-next-depth-rows.py' in out
            assert f'--row-control {control}' in out and '--voxel-audit' not in out
            assert ('--current-only' in out) == (task == '3d')
    assert '--row-control' not in launch('3d', '8', 'init.pth')


def test_footprints_keep_existing_prior_training_and_evaluation(launch, tmp_path, monkeypatch):
    (tmp_path/'data/nuscenes/bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    for name in ('footprint', 'footprint-mass', 'footprint-fast', 'footprint-ground', 'footprint-clipped'):
        monkeypatch.setenv('NEXT_VARIANT', name)
        assert f'priorocc-4d-next-{name}.py' in launch('check')
        if name == 'footprint-clipped':
            for task in ('3d', 'eval'):
                for control in ('flat', 'flip', 'sharp'):
                    assert f'--row-control {control}' in launch(f'{task}-rows-{control}', '8', 'init.pth')
        for task in ('3d', 'eval', 'stream', '3d-flat-prior', '3d-independent'):
            out = launch(task, '8', 'init.pth')
            assert f'priorocc-4d-next-{name}.py' in out
            assert '--voxel-audit' not in out
