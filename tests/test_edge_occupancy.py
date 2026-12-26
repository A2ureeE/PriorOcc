"""Boundary geometry, visible-only support and independent fixed_flux readout tests."""
import numpy as np
import pytest
import torch

from tools.eval import audit_edge_occupancy as audit


@pytest.mark.parametrize('axis', (0, 1, 2))
def test_visible_faces_counted_once_with_partition_and_overlap(axis):
    labels = np.array([4, 4, 4, 7, 17, 17, 17, 4, 2], np.uint8)
    shape = [1, 1, 1]
    shape[axis] = len(labels)
    mask = np.ones_like(labels)
    mask[7] = 0  # No edge or connection from element six to eight.
    ids, gt, regions, (a, b, truth) = audit.neighbourhood(labels.reshape(shape), mask.reshape(shape))
    assert ids.tolist() == [0, 1, 2, 3, 4, 5, 6, 8]
    assert list(zip(a, b)) == [(i, i+1) for i in range(6)]
    assert [int(x.sum()) for x in truth] == [1, 1]
    assert [ids[r].tolist() for r in regions[1:]] == [
        [2, 3], [3, 4], [2, 3, 4], [1, 5], [0, 6], [8]]
    assert gt.tolist() == [4, 4, 4, 7, 17, 17, 17, 2]


def test_diagonal_and_invalid_sites_cannot_create_boundary():
    gt = np.full((2, 2, 2), 255, np.uint8)
    gt[0, 0, 0] = 4
    gt[1, 1, 0] = 17
    selected, _, regions, graph = audit.neighbourhood(gt, np.ones_like(gt))
    assert selected.size == 2 and regions[-1].all()
    assert not graph[0].size and not graph[1].size
    assert not regions[3].any()


def test_semantic_swap_distinguished_from_correct_localization_and_collapses():
    labels = np.array([4, 7, 7, 17, 17], np.uint8).reshape(1, 5, 1)
    _, gt, regions, graph = audit.neighbourhood(labels, np.ones_like(labels))
    pred = np.array([7, 4, 7, 7, 17], np.uint8)
    cms, faces = audit.score_frame(pred, gt, regions, graph)
    # Opposite-class predictions count twice, imprecise new faces hurt precision.
    assert faces.tolist() == [[1, 2, 1, 0, 2, 0], [1, 1, 0, 0, 1, 1]]
    assert audit.face_scores(faces[0])['f1'] == pytest.approx(200/3)
    assert audit.face_scores(faces[0])['exact_recall'] == 0
    assert audit.face_scores(faces[1])['collapsed'] == 100
    assert cms[0, 4, 7] == cms[0, 7, 4] == cms[0, 17, 7] == 1
    assert cms[0].sum() == 5
    stats = audit.region_scores(cms[0])
    assert stats['error'] == 60 and stats['geo'] == 75 and stats['ped'] == 25
    assert stats['small'] == 6.25 and stats['vru'] == pytest.approx(25/3)


def test_selected_readout_agrees_with_whole_grid_and_history_gate():
    torch.manual_seed(110)
    h = audit.base.fp.PathHead('flux')
    h.occupancy = audit.base.fp.PathHead('dual')
    h.eval()
    with torch.no_grad():
        for p in h.parameters():
            p.normal_()
        obs = tuple(torch.rand(3, 4, 2, 18).half() for _ in range(2))
        table = torch.randint(-1, 12, (12, 3))
        sel = np.array([0, 2, 6, 10, 12, 19, 21, 23], np.int64)
        for step in range(5):
            pred = audit.predict(obs, h, table, step, sel)
            all_votes = audit.base.fp.query(obs, table)
            expected = h.decide(all_votes, step).numpy()[sel]
            semantic, masks = audit.base.predict(obs, h, table, step, sel)
            np.testing.assert_array_equal(pred, expected)
            np.testing.assert_array_equal(pred, np.where(masks[0], 17, semantic))


def test_aggregate_uses_temporal_and_seed_means_not_duplicated_frames():
    totals = {}
    for seed in range(2):
        for arm in audit.ARMS:
            for step in range(5):
                cm = np.zeros((len(audit.REGIONS), 18, 18), np.int64)
                cm[:, 4, 4] = 1 + step
                cm[:, 4, 17] = seed + (arm == 'edge')
                totals[seed, arm, 'all', step] = cm, np.zeros((2, 6)), cm[0].copy()
    series = [r for face, r in audit.summarize(totals, ['all']) if not face and r['region'] == 'all']
    final, = [r for r in series if r['seed'] == 'mean' and r['step'] == 'future']
    expected = [r['delta_car'] for r in series if r['seed'] != 'mean' and r['step'] in (1, 2, 3, 4)]
    assert final['delta_car'] == pytest.approx(np.mean(expected))
    assert final['plain_cpu_minus_cuda_car'] == 0
