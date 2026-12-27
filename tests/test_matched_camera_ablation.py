"""Budget and checkpoint gates for six-epoch RGB ablations."""
from types import SimpleNamespace

import pytest
from tools.eval import run_camera_followups as jobs, train_camera_mini as train
from tools.eval import train_matched_student as matched


def test_training_references_do_not_substitute_shorter_schedules(monkeypatch):
    def setup(tag):
        return SimpleNamespace(ARMS={'a':6,'b':6}),{}
    monkeypatch.setattr(matched,'setup',setup)
    for name in ('v165','v166'):
        assert str(matched.comparator(name))=='experiment_reports/v150/reflect'
        results = {key:list(map(str,cmd)) for key,cmd in jobs.stages(name)}
        assert results['train']==['train_matched_student.py',name]
        assert results['sensitivity'][1]=='experiment_reports/v150/reflect'
        assert 'experiment_reports/v131/open' not in results['sensitivity']
        assert results['sensitivity'][2:4]==[f'experiment_reports/{name}/{m}' for m in ('a','b')]
    for name in ('v146','v148','v149','v150','v156','v158','v160'):
        assert str(matched.comparator(name))=='experiment_reports/v131/open'


def test_restore_rejects_ambiguous_mean_control():
    train.restore_inference(None,dict(mode='reflect',details=None))
    for a in ('raymean','mean_nopair','nopair'):
        with pytest.raises(ValueError):
            train.restore_inference(None,dict(mode=a))
    with pytest.raises(ValueError):
        train.restore_inference(None,dict(mode='open',details=dict(experiment='v166')))


def test_pair_supervision_is_not_a_segmentation_teacher():
    def attach(data,pack):
        data.pair_sha256 = 'a'*64
    data = SimpleNamespace()
    info = {}
    matched.attach_supervision(SimpleNamespace(attach=attach),data,{},info)
    assert info == {'pair_sha256':'a'*64}
    with pytest.raises(ValueError):
        matched.attach_supervision(SimpleNamespace(attach=lambda *_:None),SimpleNamespace(),{}, {})
