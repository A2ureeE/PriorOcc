import pytest
import torch

from tools.eval.audit_teacher_overlap import counts


def test_effective_teacher_mass_and_mutually_exclusive_partition():
    s = torch.zeros(1,17,1,6)
    s[0,7,0,[0,2,3,4,5]] = 1.
    s[0,4,0,[3,4]] = 1.
    q = torch.zeros_like(s)
    q[0,4,0,[1,2]] = 1.
    q[0,7,0,[3,5]] = 1.
    q[0,4,0,4] = .25
    q[0,11,0,4] = .75
    result = counts(s/s.sum(1,keepdim=True).clamp_min(1),q)
    assert result['teacher'] == 5 and result['surface'] == 5
    assert result['fill'] == result['conflict'] == result['overlap_single'] == 1
    assert result['overlap_mixed'] == 2 and result['mixed_mass'] == 1.25
    assert result['visible_7'] == 4 and result['absent_7'] == 2
    with pytest.raises(ValueError):
        counts(s,q[:,:,:,:5])
