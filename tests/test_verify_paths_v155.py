import numpy as np
import pytest

from tools.eval import verify_paths_v155 as check


def test_distinguish_correct_wrong_and_false_foreground():
    before = np.zeros((18, 18), np.int64)
    before[[4, 17], 17] = [12, 15]
    after = before.copy()
    after[4, 4], after[4, 7], after[17, 4] = 2, 3, 4
    after[4, 17] -= 5
    after[17, 17] -= 4
    assert check.additions(before, after) == (2, 3, 4)
    with pytest.raises(ValueError):
        check.additions(after, before)
    after[17, 4] += 1
    with pytest.raises(ValueError):
        check.additions(before, after)


def test_all_classes_must_have_lower_threshold():
    meta = {k: dict(gate_threshold=[value]*17+[1.]) for k, value in [('open', 1.), ('winner', .95)]}
    assert len(check.lower(meta)) == 17
    meta['winner']['gate_threshold'][4] = 1.02
    with pytest.raises(ValueError):
        check.lower(meta)
