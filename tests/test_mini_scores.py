import numpy as np
import pytest

from tools.eval import cross_decision as cross
from tools.eval import mini_scores as scores
from tools.eval import train_camera_mini as mini


def config(name,a,b):
    return dict(model='test',seed=0,fold=5,sha256='w',train_scenes=['x'],calibration='k',
                ego='acceleration',epochs=8,samples=2048,train_anchors=206,decision=name,
                routes=dict(fixed_flux=dict(occupancy=a,semantic=b)))


def test_joint_gate_keeps_independent_semantics():
    i,c = config('independent','G1','S1'),config('coupled','G2','S2')
    heads = cross.cross(i,c)
    assert heads['ci']==dict(occupancy='G2',semantic='S1')
    assert heads['ic']==dict(occupancy='G1',semantic='S2')
    assert i['routes']['fixed_flux']==heads['ii']
    for bad in [dict(seed=1),dict(sha256='b'),dict(calibration='e'),dict(train_scenes=['val'])]:
        with pytest.raises(ValueError):
            cross.cross(i,dict(c,**bad))


def test_agreement_preserves_every_occupied_label():
    answer = cross.fill(np.array([17,17,7,4,17],dtype=np.uint8),
                        np.array([2,3,9,17,17],dtype=np.uint8),
                        np.array([2,4,9,17,17],dtype=np.uint8))
    assert answer.dtype==np.uint8 and answer.tolist()==[2,17,7,4,17]


def test_visible_matrices_capture_free_and_confusions():
    y = np.array([0,3,17,17,255,6],np.uint8)
    mask = np.array([True,True,True,False,True,True])
    estimate = np.array([3,3,3,6,2,17],np.uint8)
    hit = scores.confusion(y,mask,estimate)
    assert hit.sum()==4 and hit[17,3]==hit[3,3]==hit[0,3]==hit[6,17]==1
    with pytest.raises(ValueError):
        scores.confusion(y,mask,np.full_like(y,18))


def test_fail_closed_on_boundaries():
    ids = [12,13,14,15,16,17,18,19]
    scenes = ['A']*7+['B']
    scores.validate_step(ids,scenes,2,4,{2})
    scores.validate_step(ids,scenes,0,0,{2})
    for j,k in [(0,1),(3,4),(2,5),(6,2),(-1,0)]:
        with pytest.raises(ValueError):
            scores.validate_step(ids,scenes,j,k,{2,3})
    with pytest.raises(ValueError):
        scores.validate_step([1,2,3,4,5,6,8],['A']*7,2,4,{2})


def test_each_train_anchor_once_last_two_kept():
    ids = list(range(11,217))
    a = mini.batches(ids,41,0)
    assert len(a)==52 and all(len(x)==4 for x in a[:-1]) and len(a[-1])==2
    assert sorted(i for batch in a for i in batch)==ids
    assert a==mini.batches(ids,41,0) and a!=mini.batches(ids,41,1)
    with pytest.raises(ValueError):
        mini.batches([1,2,1],0,0)

def test_finetune_preserves_camera_calibration_without_visual_cache(tmp_path,monkeypatch):
    import json
    from types import SimpleNamespace
    from pathlib import Path
    monkeypatch.chdir(tmp_path)
    Path('experiment_reports').mkdir()
    Path('experiment_reports/v131_audit.json').write_text(json.dumps({
        'input_manifest':'checked','foreground':'checked'}))
    monkeypatch.setattr(mini,'digest',lambda *_:'checked')
    monkeypatch.setattr(mini,'origin',lambda *_:None)
    monkeypatch.setattr(mini.b,'scene_split',lambda *_:([0],[1]))
    calibrated = {k:object() for k in ('K','s2e','gt_paths','has_prev','scenes')}
    monkeypatch.setattr(mini.b,'input_cache',lambda *a,**kw:dict(calibrated,feats='unused'))
    monkeypatch.setattr(mini.ar,'Windows',lambda pack,name:name)
    checks = []
    class Checked(Exception):
        pass
    def inspect(pack,split):
        assert pack==calibrated
        checks.append(split)
        if split=='test':
            raise Checked()
    monkeypatch.setattr(mini.ar,'geometry',inspect)
    monkeypatch.setattr(mini.torch,'set_num_threads',lambda *_:None)
    monkeypatch.setattr(mini.torch.backends.cudnn,'allow_tf32',False)
    monkeypatch.setattr(mini.torch.backends.cuda.matmul,'allow_tf32',False)
    args = SimpleNamespace(epochs=1,modes=['before'],out=tmp_path/'out',work=tmp_path/'work')
    with pytest.raises(Checked):
        mini.run(args)
    assert checks==['train','test']
