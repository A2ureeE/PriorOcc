"""Prescribed geometry and class decisions with known output contributions."""
import numpy as np
import pytest

from tools.eval import summarize_v181 as score


def cm(labels, cls, gate):
    pred = np.where(gate, cls, 17)
    return np.bincount(18*labels+pred, minlength=324).reshape(18, 18)


def known():
    truth = np.arange(18)
    # Two exchanged classes and one omitted occupied site.
    base = np.array([1, 0, *range(2, 17), 0])
    perfect = np.minimum(truth, 16)
    gate = (truth < 17) & (truth != 2)
    true_gate = truth < 17
    table = []
    for cls, occ in ((base, gate), (perfect, gate), (base, true_gate), (perfect, true_gate)):
        table.append([cm(truth, cls, occ), cm(truth, cls, gate),
                      cm(truth, base, occ), cm(truth, cls, true_gate)])
    return np.array(table)


def test_fixed_gate_and_order_average():
    one = known()
    values, details = score.measurements(np.stack([one, one]))
    np.testing.assert_allclose(values['miou17'][0], np.array([14, 16, 15, 17])*100./17.)
    np.testing.assert_allclose(values['gt_gate_miou'][1], np.array([15, 17, 15, 17])*100./17.)
    np.testing.assert_allclose(values['class_term'][0], np.array([0, 2, 0, 2])*100./17.)
    np.testing.assert_allclose(values['gate_term'][1], np.array([0, 0, 1, 1])*100./17.)
    np.testing.assert_allclose(details['joint'][0, 3], 100.)
    effect = score.contrast(values['miou17'])
    np.testing.assert_allclose(effect['interaction'], 0., atol=1.e-10)
    np.testing.assert_allclose(effect['combined'], 300./17.)


def test_grouped_counts_and_inventory():
    scenes = np.array(score.audit.SCENES)
    bank = np.broadcast_to(known(), (2, 4, 4, 4, 18, 18)).copy()
    expected = bank[0, :, 0, 0].copy()
    np.testing.assert_array_equal(score.check_matrix(bank[0], expected), 0)
    tables = score.summary_tables(bank, scenes)
    assert len(tables['scores']) == 9*3*4
    assert len(tables['effects']) == 9*3*len(score.SIGNS)
    assert len(tables['classes']) == 9*3*(4+len(score.SIGNS))*17
    row, = [r for r in tables['effects']
            if r['subset'] == 'all' and r['seed'] == 'mean' and r['name'] == 'combined']
    assert row['miou17'] == pytest.approx(300./17.)
    bank[0, 0, 3, 1] = bank[0, 0, 3, 0]
    with pytest.raises(ValueError, match='Clean gate'):
        score.check_matrix(bank[0], expected)


def test_reject_gt_semantics_and_label_drift():
    table = known()[None]
    ref = table[:, 0, 0].copy()
    table[0, 2, 3, 0] = np.roll(table[0, 2, 3, 0], 1)
    with pytest.raises(ValueError, match='Conditional class'):
        score.check_matrix(table, ref)
    table[0, 2, 3, 1, 0] += 1
    with pytest.raises(ValueError, match='GT histogram'):
        score.check_matrix(table, ref)
