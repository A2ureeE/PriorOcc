import json
from types import SimpleNamespace
import pytest
import torch
from tools.eval import stream_trained_camera as replay


def test_reject_wrong_weights_before_deserialization(tmp_path):
    p = tmp_path/'student_0.pt'
    p.write_bytes(b'raw')
    p.with_suffix('.json').write_text(json.dumps({'sha256':'mismatch'}))
    with pytest.raises(ValueError,match='checkpoint'):
        replay.load_stream(p)
    with pytest.raises(ValueError,match='checkpoint'):
        replay.load_stream(p,fused=True)


def test_fused_loader_preserves_stream_and_state(monkeypatch,tmp_path):
    pytest.importorskip('triton')
    from tools.eval import lift_inference_v152 as fast
    m = SimpleNamespace(training=False,variant='Real_v96_both',height_mode='layers',
                        student=True,requires_prior=False)
    checkpoint = tmp_path/'student.pt'
    checkpoint.with_suffix('.json').write_text('{}')
    monkeypatch.setattr(replay,'load_core',lambda f,a:SimpleNamespace(cuda=lambda:m))
    monkeypatch.setattr(replay.Stream,'from_student',
                        lambda model: SimpleNamespace(model=model,previous=None,encoder=object()))
    x = replay.load_stream(checkpoint)
    y = replay.load_stream(checkpoint,fused=True)
    assert x.model is m and y.model.base is m and y.previous is None
    assert isinstance(y.model,fast.FusedSpatial) and not y.model.requires_prior
    m.requires_prior=True
    with pytest.raises(ValueError):
        replay.load_stream(checkpoint,fused=True)


def test_reject_partial_benchmark_and_use_mean_for_throughput():
    rows = [dict(id=i,elapsed_ms=10 if i%3 else 40,hot=i>=8) for i in range(162)]
    result = replay.summary(rows)
    assert result['n']==154 and result['median_ms']==10
    assert result['fps']==pytest.approx(154000/sum(row['elapsed_ms'] for row in rows[8:]))
    with pytest.raises(ValueError):
        replay.summary(rows[:-1])
    rows[-1]['elapsed_ms'] = float('nan')
    with pytest.raises(ValueError):
        replay.summary(rows)


def test_only_eval_rgb_model_can_stream(monkeypatch):
    from tools.eval import stream_priorocc
    student = SimpleNamespace(training=False,projector=None,encoder=object(),
                spatial=SimpleNamespace(requires_prior=False,student=True),
                head=SimpleNamespace(mode='flux',occupancy=SimpleNamespace(mode='dual')))
    monkeypatch.setattr(stream_priorocc.path_kernel,'prepare',lambda head:head)
    s = replay.Stream.from_student(student)
    assert s.encoder is student.encoder and s.model is student.spatial
    assert s.paths is student.head and s.previous is None and s.ego=='acceleration'
    s.previous = torch.ones(1)
    s.length = 3
    s.reset()
    assert s.previous is None and s.length==0
    student.spatial.requires_prior = True
    with pytest.raises(ValueError):
        replay.Stream.from_student(student)
    student.spatial.requires_prior = False
    student.projector = object()
    with pytest.raises(ValueError):
        replay.Stream.from_student(student)
