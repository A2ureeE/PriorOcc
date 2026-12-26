import pytest
from tools.eval.summarize_student_replication import NAMES, SEEDS, METHOD, summarize


def test_replication_pairs_before_averaging_and_rejects_partial_coverage():
    rows = [dict(run='x',model=name,seed=s,scene=k,method=METHOD,miou3d=12+s+j*(s-1))
            for k in ('all','left') for s in SEEDS for j,name in enumerate(NAMES)]
    changes,summary = summarize(rows[::-1])
    assert [x['delta'] for x in changes[:4]]==[-1,0,1,2]
    assert summary[0]['base']==13.5 and summary[0]['early']==14
    assert summary[0]['positive']==2 and summary[0]['delta']==.5
    with pytest.raises(ValueError):
        summarize(rows+rows[:1])
    with pytest.raises(ValueError):
        summarize(rows[:-1])
