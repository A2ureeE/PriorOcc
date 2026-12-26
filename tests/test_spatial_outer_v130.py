from types import SimpleNamespace

import pytest
import torch

from tools.eval import spatial_outer_v130 as s


def dataset():
    scenes = [scene for pair in s.m.FOLDS.values() for scene in pair for _ in range(7)]
    return SimpleNamespace(pack={'scenes': scenes}, ids=list(range(42)), anchors=set(range(2, 42, 7)))


def test_exact_scene_and_anchor_holdout():
    d = dataset()
    train, anchors = s.training_ids(d, 'A')
    assert train == list(range(14, 42))
    assert anchors == [16, 23, 30, 37]
    d.anchors.add(19)
    with pytest.raises(ValueError):
        s.training_ids(d, 'A')


def test_teacher_supervision_access_restricted_to_train_rows():
    hard = torch.ones(1, 19, 2, 2)
    fake = {i: (hard, None) for i in (2, 5)}
    q = s.train_teacher(fake, [2, 5])
    assert set(q) == {2, 5}
    torch.testing.assert_close(q[5].sum(1), torch.ones(1, 1, 1))


def test_v109_both_has_expected_loss_branches():
    s.verify_variant()
    with pytest.raises(ValueError):
        s.verify_variant('Real_v109_guard')


def test_spatial_supervision_never_reads_held_frame_tensors(monkeypatch):
    d = dataset()
    train, _ = s.training_ids(d, 'C')
    labels = {i: torch.tensor([4, 4, 17]) for i in train}
    d.strata = SimpleNamespace(labels=labels, masks={i: torch.ones(3, dtype=torch.bool) for i in train})
    d.pack.update(s2e={i: i for i in train}, K={i: None for i in train}, gt_paths=[])
    teacher = {i: (torch.ones(1, 19, 2, 2), None) for i in train}
    monkeypatch.setattr(s.bench.city_supervision, 'load', lambda path, ids, paths: (teacher, 'abc'))
    monkeypatch.setattr(s.bench, 'make_frustum_ego', lambda i, K, device: i)
    monkeypatch.setattr(s.bench.surface, 'surface_targets', lambda i, y, mask, grid: (i, y))
    weights, q, targets, digest = s.setup_targets(d, train)
    assert digest == 'abc' and set(q) == set(targets) == set(train)
    assert weights[4].item() == pytest.approx(1.) and weights[-1].item() == 1.


def test_path_fit_records_replay_both_semantic_and_occupancy():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(401)
    sets = [(torch.rand(16, 6, 18, generator=g), torch.randint(18, (16,), generator=g)) for _ in range(5)]
    head, record = s.fit_paths(sets, seed=0, epochs=2)
    restored = s.fp.PathHead.restore('fixed_flux', record)
    assert len(record['occupancy']['routes']) == 5
    assert head.direction.abs().sum() > 0
    for k, (x, _) in enumerate(sets):
        torch.testing.assert_close(head.decide(x, k), restored.decide(x, k), rtol=0, atol=0)
        torch.testing.assert_close(head.occupancy(x, k), restored.occupancy(x, k), rtol=0, atol=0)
    with pytest.raises(ValueError):
        s.fit_paths(sets[:4], 0, 1)
    bad = sets.copy()
    bad[4] = tuple(t[:-1] for t in bad[4])
    with pytest.raises(ValueError):
        s.fit_paths(bad, 0, 1)


def test_checkpoint_cannot_resume_with_different_training_indices(tmp_path):
    model = torch.nn.Linear(1, 1)
    protocol = dict(fold='A', train=[10], seed=0, epochs=6, student=s.probe.MODEL, hashes={'input':'abc'})
    s.save_student(model, protocol, tmp_path)
    replay = torch.nn.Linear(1, 1)
    s.restore_student(replay, protocol, tmp_path)
    torch.testing.assert_close(model.weight, replay.weight, rtol=0, atol=0)
    with pytest.raises(ValueError):
        s.restore_student(replay, dict(protocol, train=[9]), tmp_path)
    with pytest.raises(ValueError):
        s.restore_student(replay, dict(protocol, fold='C'), tmp_path)
    with pytest.raises(ValueError):
        s.restore_student(replay, dict(protocol, hashes={'input': 'abd'}), tmp_path)
