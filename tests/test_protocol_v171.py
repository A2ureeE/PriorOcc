import pytest
import torch
from types import SimpleNamespace
from tools.eval import protocol_v171 as spec, train_causal_camera as run


def payload(mode):
    return dict(model=spec.views.train.BASE_MODEL,mode=mode,use_history=True,teacher=None,epochs=6,
                temporal_objective='independent',details={'experiment':'v171'},
                training=[dict(epoch=i,**{'history_'+mode:1.}) for i in range(1,7)])


def test_training_identity_and_mislabelling():
    record = []
    mock = SimpleNamespace(projector=None,set_history=record.append)
    for mode in spec.ARMS:
        spec.restore(mock,payload(mode))
    assert record==list(spec.ARMS)
    wrong = payload('trade')
    wrong['mode'] = 'pooled'
    with pytest.raises(ValueError):
        spec.restore(mock,wrong)
    wrong = payload('trade')
    wrong['training'][3]['history_other'] = 1.
    with pytest.raises(ValueError):
        spec.restore(mock,wrong)
    mock.projector = object()
    with pytest.raises(ValueError):
        spec.restore(mock,payload('trade'))


@pytest.mark.parametrize('active',[(False,False),(True,True),(False,True),(True,False)])
def test_no_feedback_across_windows(monkeypatch,active):
    from torch import nn
    model = spec.Student.__new__(spec.Student)
    nn.Module.__init__(model)
    model.use_history = True
    model.spatial = SimpleNamespace(variant=spec.views.train.BASE_MODEL)
    model.set_history('direct')
    rows = tuple(j for j,x in enumerate(active) if x)

    def fake_frame(self,frame,train):
        assert hasattr(self.spatial,'live_transform')==(frame=='now' and bool(rows))
        return torch.zeros(1).expand(len(rows) if frame=='past' else 2,200,200,16,18),None,None,None

    def forward(self,return_loss,rescale,**batch):
        if rows:
            with torch.no_grad():
                self._frame('past',False)
            lookup = self.spatial.live_transform.source.tolist()
            assert lookup==[rows.index(i) if i in rows else -1 for i in range(2)]
        self._frame('now',return_loss)
        if rescale:
            raise LookupError('simulated reader failure')
        return 2

    monkeypatch.setattr(spec.views.Student,'_frame',fake_frame)
    monkeypatch.setattr(spec.views.Student,'forward',forward)
    obs = dict(image_valid=torch.tensor([[a,True] for a in active]),prev2cur=torch.eye(4).repeat(2,2,1,1))
    with pytest.raises(LookupError):
        model(return_loss=False,rescale=True,**obs)
    for flag in (False,True):
        assert model(return_loss=flag,**obs)==2
        assert model.pending is None and not hasattr(model.spatial,'live_transform')


def test_loader_rejects_changed_source(tmp_path):
    _,details = run.identity('v171')
    meta = dict(payload('direct'),seed=0,details={**details,'protocol':'feedback'})
    with pytest.raises(ValueError,match='mismatched student'):
        run.restore(tmp_path/'direct'/'student_0.pt',meta)
