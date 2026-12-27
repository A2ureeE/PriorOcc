"""No extra width for the 19-class teacher. Preserve target group mass."""
import numpy as np
import pytest

from tools.eval import fine_v201 as fine, lesson_v201 as lesson, probe_v201 as runner


def sample():
    rng = np.random.default_rng(201)
    q = rng.dirichlet(np.ones(17), (4224, 2)).astype(np.float32)
    x = dict(q=q, anchor=q[:, 0], average=q.mean(1), mass=np.tile([.3, .2], (4224, 1)),
             candidate=np.tile([4, 8], (4224, 1)), band=np.tile([.4, .2], (4224, 1)),
             profile=np.ones((4224, 7), np.float32))
    soft = rng.dirichlet(np.ones(19), (6, 32, 88)).transpose(0, 3, 1, 2).astype(np.float16)
    return x, soft


def test_calibration_is_an_exact_equal_width_legacy_endpoint():
    x, teacher = sample()
    features, arms, moved = fine.design(x, teacher)
    base, original = fine.ctx.design(x, teacher)
    np.testing.assert_array_equal(features[:, arms['aligned']], base[:, original['fine']])
    np.testing.assert_array_equal(features[:, arms['reference']], base[:, original['aligned']])
    assert {len(v) for k, v in arms.items() if k != 'reference'} == {435}
    assert set(moved) == set(fine.CHANGES)
    for values in moved.values():
        assert (values > 0.).all() and (values < 1.).all()
    for name in set(arms)-{'reference', 'pure'}:
        np.testing.assert_array_equal(arms[name][:378], arms['reference'])


def test_changed_teacher_never_changes_pure_or_another_camera():
    x, teacher = sample()
    a, arms, _ = fine.design(x, teacher)
    teacher[0] = teacher[0, ::-1].copy()
    b, _, _ = fine.design(x, teacher)
    np.testing.assert_array_equal(a[:, arms['pure']], b[:, arms['pure']])
    np.testing.assert_array_equal(a[704:], b[704:])
    assert not np.array_equal(a[:704, arms['aligned']], b[:704, arms['aligned']])


def test_conditional_members_change_without_altering_coarse_totals_or_row():
    _, soft = sample()
    raw = fine.f.quadrants(soft.astype(np.float32), 'aligned').mean(1)
    row = fine.f.cell_mean(raw)
    shifted = fine.relocated(raw, 'half_row')
    np.testing.assert_array_equal(shifted[0], raw[22])
    np.testing.assert_array_equal(shifted[22], raw[0])
    for source in (shifted, row, fine.relocated(raw, 'neighbor')):
        result = fine.redistribute(raw, source, row)
        for ids in fine.GROUPS:
            np.testing.assert_allclose(result[:, ids].sum(1), raw[:, ids].sum(1),
                                       atol=2.e-7, rtol=0.)
    np.testing.assert_allclose(fine.f.cell_mean(fine.redistribute(raw, row, row)),
                               row, atol=2.e-7, rtol=0.)


def test_empty_donor_falls_back_to_actual_row_members():
    p = np.zeros((2, 19), np.float32)
    p[0, 13:16] = [.3, .1, .6]
    p[1, 0] = 1.
    row = np.full_like(p, p.mean(0))
    result = fine.redistribute(p, p[::-1], row)
    np.testing.assert_allclose(result, p, atol=2.e-7)
    with pytest.raises(ValueError, match='Row must'):
        fine.redistribute(p, p[::-1], np.zeros_like(row))


def test_training_targets_and_held_student_outputs_are_separate():
    rng = np.random.default_rng(201)
    arms = {k for a, b in lesson.LESSONS.values() for k in (a, b)}
    pred = {key: {role: rng.dirichlet(np.ones(17), 6) for role in lesson.ROLES} for key in arms}
    signals = lesson.signals(pred)
    for role in lesson.ROLES:
        for j, (a, b) in enumerate(lesson.LESSONS.values()):
            np.testing.assert_allclose(signals[role][:, j], pred[b][role]-pred[a][role])
    x, _ = sample()
    x = {k: v[:6] for k, v in x.items()}
    design = rng.normal(size=(6, 512))
    n_output = (1+len(lesson.LESSONS))*17
    model = lesson.parent.Solution(np.zeros((256, n_output)), np.zeros(n_output), None, 1, .1)
    results, _ = lesson.deploy(design, x, dict.fromkeys(lesson.ROLES, model))
    assert len(results) == len(lesson.LESSONS)+1
    for values in results.values():
        for k, v in values.items():
            np.testing.assert_allclose(v, lesson.original(x)[k], atol=1.e-7)


def test_student_gt_and_regularization_match_v192():
    rng = np.random.default_rng(201)
    design = rng.standard_normal((90, 512))
    design = np.column_stack((design, np.ones(len(design))))
    rhs = rng.standard_normal((513, (len(lesson.LESSONS)+1)*17))
    gram = design.T@design
    base = lesson.parent.solve(gram, rhs[:, :(len(lesson.parent.TARGETS)+1)*17], 256)
    new = lesson.solve(gram, rhs, 256)
    assert base.ridge == new.ridge
    np.testing.assert_allclose(base.beta[:, :17], new.beta[:, :17], rtol=1.e-10)
    assert runner.WIDTHS == ('context', 256, 512)
