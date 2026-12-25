"""Unit tests for Bregman subrow projection, multi-view coherence gating,
anisotropic sub-column factorization, and tolerance perturbation helpers.
"""
import importlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('_coherent_ground_tests')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
gl = importlib.import_module('_coherent_ground_tests.ground_lift')
gr = importlib.import_module('_coherent_ground_tests.ground_rows')
tol = types.SimpleNamespace(**runpy.run_path(str(ROOT / 'tools/eval/probe_subrow_tolerance.py')))


def test_bregman_conserves_row_sums_and_cell_marginals():
    gen = torch.Generator().manual_seed(17)
    pair = (torch.rand(3, 2, 16, 44, generator=gen) * 0.5).requires_grad_()
    rows = torch.rand(3, 4, 16, 44, generator=gen) * 1.6 - 0.8
    rows = (rows - rows.mean(1, True)).detach().requires_grad_()
    planes = gl.bregman_partition_ground(pair, rows)
    assert planes.shape == (3, 2, 64, 44)
    assert (planes >= 0).all() and torch.isfinite(planes).all()
    mass = pair.sum(1, True)
    row_sum = planes.sum(1).reshape(3, 16, 4, 44)
    torch.testing.assert_close(row_sum, mass.permute(0, 2, 1, 3).expand(-1, -1, 4, -1), atol=1e-5, rtol=1e-5)
    sharp = gl.sharpen_ground(pair)
    cell_mean = planes.reshape(3, 2, 16, 4, 44).mean(3)
    torch.testing.assert_close(cell_mean, sharp, atol=1e-4, rtol=1e-4)
    planes.sum().backward()
    assert torch.isfinite(pair.grad).all() and torch.isfinite(rows.grad).all()


def test_bregman_zero_rows_and_class_swap_symmetry():
    gen = torch.Generator().manual_seed(29)
    pair = torch.rand(2, 2, 8, 12, generator=gen) * 0.6 + 0.01
    rows = torch.randn(2, 4, 8, 12, generator=gen) * 0.5
    rows = rows - rows.mean(1, True)
    zero_out = gl.bregman_partition_ground(pair, torch.zeros_like(rows))
    sharp = gl.sharpen_ground(pair)
    torch.testing.assert_close(zero_out.reshape(2, 2, 8, 4, 12).mean(3), sharp, atol=1e-4, rtol=1e-4)
    a = gl.bregman_partition_ground(pair, rows)
    b = gl.bregman_partition_ground(pair.flip(1), -rows).flip(1)
    torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_coherent_projection_gates_conflicts_and_preserves_agreement():
    rays = torch.zeros(3, 12, 3)
    rays[..., 1] = 0.40  # lands cleanly inside subrow 2/3 of cell row 2 for H=4
    sup = torch.ones(3, 12)
    pair = torch.tensor([0.5, 0.5]).view(1, 2, 1, 1).expand(3, 2, 4, 4).clone()
    rows_agree = torch.tensor([-0.6, -0.6, 0.6, 0.6]).view(1, 4, 1, 1).expand(3, 4, 4, 4).clone()
    rows_cancel = rows_agree.clone()
    rows_cancel[1] = -rows_agree[1]
    rows_cancel[2] = 0.0
    o_sharp = gl.coherent_partition_projection(pair, torch.zeros_like(rows_agree), rays, sup)
    o_agree = gl.coherent_partition_projection(pair, rows_agree, rays, sup)
    o_cancel = gl.coherent_partition_projection(pair, rows_cancel, rays, sup)
    assert (o_agree - o_sharp).abs().max() > 0.1
    torch.testing.assert_close(o_cancel, o_sharp, atol=1e-6, rtol=1e-6)
    # View-order permutation invariance
    perm = torch.tensor([2, 0, 1])
    o_perm = gl.coherent_partition_projection(pair[perm], rows_cancel[perm], rays[perm], sup[perm])
    torch.testing.assert_close(o_perm, o_cancel, atol=1e-6, rtol=1e-6)
    # Gradient finiteness
    p_grad = pair.clone().requires_grad_()
    r_grad = rows_agree.clone().requires_grad_()
    gl.coherent_partition_projection(p_grad, r_grad, rays, sup).sum().backward()
    assert torch.isfinite(p_grad.grad).all() and torch.isfinite(r_grad.grad).all()


def test_grouped_anisotropic_logits_matches_conv2d_and_gradients():
    gen = torch.Generator().manual_seed(77)
    h = torch.randn(2, 64, 6, 8, generator=gen, requires_grad=True)
    w = torch.randn(17, 64, 1, 1, generator=gen, requires_grad=True)
    b = torch.randn(17, generator=gen, requires_grad=True)
    ref = F.conv2d(h, w, b)
    g_ref = torch.autograd.grad(ref.sum(), (h, w, b), retain_graph=True)
    logits, rmargin, cscores = gr.grouped_anisotropic_logits(h, w, b, rows=4, cols=4, col_classes=(6, 7))
    torch.testing.assert_close(logits, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rmargin.mean(1), ref[:, 13] - ref[:, 11], atol=1e-5, rtol=1e-5)
    assert cscores.shape == (2, 2, 4, 6, 8)
    assert cscores.mean(2).abs().max() < 1e-5
    g_new = torch.autograd.grad(logits.sum(), (h, w, b))
    for a, c in zip(g_ref, g_new):
        torch.testing.assert_close(a, c, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError):
        gr.grouped_anisotropic_logits(h, w, b, rows=4, cols=4, col_classes=(11,))


def test_subcol_loss_and_offsets_symmetry():
    labels = torch.full((2, 16, 32), 11, dtype=torch.long)
    labels[:, :, 0:8] = 7   # pedestrian in column 0 (far left)
    labels[:, :, 24:32] = 6 # motorcycle in column 3 (far right)
    frac_ped, n_ped = gr.col_targets(labels, (4, 4), 7, cols=4)
    assert (n_ped > 0).all()
    cscores = torch.randn(2, 2, 4, 4, 4, requires_grad=True)
    loss = gr.subcol_loss(cscores, labels, class_ids=(6, 7))
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(cscores.grad).all()
    off = gr.subcol_offsets(cscores.detach())
    assert off.shape == (2, 2, 4, 4) and off.abs().max() <= 0.375
    torch.testing.assert_close(gr.subcol_offsets(cscores.detach().flip(2)), -off, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(gr.subcol_offsets(torch.zeros_like(cscores)), torch.zeros_like(off))


def test_subrow_perturbations_and_ordering_stats():
    gen = torch.Generator().manual_seed(91)
    obs = torch.rand(3, 4, 16, 44, generator=gen) - 0.5
    obs = obs - obs.mean(1, True)
    clean_s = tol.subrow_ordering_stats(obs, tol.perturb_subrows(obs, 'clean', 123))
    assert pytest.approx(100.0 * clean_s[0] / clean_s[1], abs=1e-5) == 100.0
    assert pytest.approx(100.0 * clean_s[2] / clean_s[3], abs=1e-5) == 100.0
    flat_s = tol.subrow_ordering_stats(obs, tol.perturb_subrows(obs, 'flat', 123))
    assert pytest.approx(100.0 * flat_s[0] / flat_s[1], abs=1e-5) == 50.0
    assert flat_s[2] == 0.0
    # Determinism & zero-mean preservation
    for kind in ('adj_50', 'shift_050', 'perm_50', 'drop_50'):
        a = tol.perturb_subrows(obs, kind, 42)
        b = tol.perturb_subrows(obs, kind, 42)
        assert torch.equal(a, b)
        assert a.mean(1).abs().max() < 1e-5


def test_bregman_and_coherent_launch_variants(tmp_path):
    tools = tmp_path / 'tools'
    tools.mkdir()
    shutil.copy(ROOT / 'tools/run_4d_next.sh', tools)
    fake = tmp_path / 'python_stub'
    fake.write_text('#!/usr/bin/env bash\necho "$@"\n')
    fake.chmod(0o755)
    (tmp_path / 'init.pth').write_bytes(b'ok')
    (tmp_path / 'work').mkdir()
    data = tmp_path / 'data/nuscenes'
    data.mkdir(parents=True)
    for split in ('train', 'val'):
        for suffix in ('', '_2s'):
            (data / f'bevdetv2-nuscenes_infos_{split}_forecast{suffix}.pkl').write_bytes(b'ok')
    (data / 'bevdetv2-nuscenes_infos_val.pkl').write_bytes(b'ok')
    for variant in ('footprint-bregman', 'footprint-coherent'):
        env = dict(os.environ, PYTHON=str(fake), INIT='init.pth', WORK_DIR='work', NEXT_VARIANT=variant)
        cfg_file = ROOT / f'projects/configs/priorocc/priorocc-4d-next-{variant}.py'
        assert cfg_file.exists(), f'Missing config {cfg_file}'
        for task in ('check', '3d', '3d-rows-flat', '3d-rows-flip', '3d-rows-sharp', 'eval', 'stream'):
            args = [task] if task == 'check' else [task, '8', 'init.pth']
            res = subprocess.run(['bash', str(tools / 'run_4d_next.sh'), *args],
                                 capture_output=True, text=True, env=env)
            assert res.returncode == 0, f'{variant} {task}: {res.stderr}'
            assert f'priorocc-4d-next-{variant}.py' in res.stdout
            if task.startswith('3d-rows-'):
                assert f'--row-control {task.split("-")[-1]}' in res.stdout
