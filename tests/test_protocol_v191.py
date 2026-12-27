from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn

from tools.eval import protocol_v191 as p, student_run_v191 as entry
from tools.eval import student_run_v175 as v175


class TinyWindows:
    split = 'train'
    identity = 'synthetic'

    def __init__(self, lengths=(11, 13, 19), gap=None):
        self.indices, self.infos = [], []
        for scene, length in enumerate(lengths):
            for k in range(length + 6):
                if 2 <= k < length+2 and len(self.infos) != gap:
                    self.indices.append(len(self.infos))
                self.infos.append(dict(scene_name=scene, token=f'{scene}/{k}',
                                       prev=f'{scene}/{k-1}' if k else ''))
        self.tokens = tuple(self.infos[t]['token'] for t in self.indices)
        self.scenes = tuple(self.infos[t]['scene_name'] for t in self.indices)
        self._lidar = [str(i) for i in range(len(self.infos))]
        self.loads = []

    def __len__(self):
        return len(self.tokens)

    def _index(self, i):
        return self.indices[i]

    def geometry(self, i):
        t = self.indices[i]
        return dict(K=np.array([t-1, t]), s2e=np.array([t-1, t]), image_valid=np.ones(2, bool),
                    prev2cur=np.zeros(2), gaps=np.ones(2))

    def _target(self, t):
        self.loads.append(t)
        return np.array(t), np.array(True)


@pytest.mark.parametrize('lengths', [(1,), (4,), (7, 9), (10, 17, 19), (1, 1, 1, 1, 1)])
@pytest.mark.parametrize('mode', p.ARMS)
def test_complete_schedule_and_mirror_replay(lengths, mode):
    ds = TinyWindows(lengths, gap=8)
    prev = p.ancestry(ds)
    visits = np.zeros((len(ds), 6), int)
    for epoch in range(6):
        plan = p.batches(ds, mode, 1, epoch)
        assert plan == p.batches(ds, mode, 1, epoch)
        assert sorted(i for ids in plan for i in ids) == list(range(len(ds)))
        assert [len(b) for b in plan] == [min(4, len(ds)-i) for i in range(0, len(ds), 4)]
        if mode == 'frozen':
            assert plan == v175.batches(len(ds), 1, epoch, 4)
        if mode.endswith('_reuse'):
            assert plan == p.batches(ds, mode.replace('_reuse', '_sync'), 1, epoch)
        for ids in plan:
            tokens = [ds.tokens[i] for i in ids]
            parents = p.links(prev, tokens)
            sync = mode.endswith(('_sync', '_reuse'))
            flags = np.array(p.flags(tokens, parents, 1, epoch, sync)).reshape(-1, 6)
            visits[ids] += flags
            for pos, j in enumerate(parents):
                if j >= 0:
                    assert ds.indices[ids[j]]+1 == ds.indices[ids[pos]]
                    assert ds.scenes[ids[j]] == ds.scenes[ids[pos]]
                    if sync:
                        assert (flags[pos] == flags[j]).all()
        if epoch % 2:
            assert (visits == (epoch+1)//2).all()


def test_untrusted_history_and_missing_anchor():
    ds = TinyWindows(gap=4)
    assert p.links(p.ancestry(ds), (ds.tokens[0], ds.tokens[2])) == (-1, -1)
    with pytest.raises(ValueError):
        p.links(p.ancestry(ds), ds.tokens[:2]*2)
    with pytest.raises(ValueError):
        p.flags(('a', 'b', 'c'), (1, 2, 1), 0, 0, True)
    with pytest.raises(ValueError):
        p.batches(ds, 'chain_sync', 0, 0, 2)
    ds.infos[3]['prev'] = 'future'
    with pytest.raises(ValueError):
        p.ancestry(ds)
    ds.split = 'val'
    with pytest.raises(ValueError):
        p.GroupedWindows(ds)


def test_grouped_io_is_step_local_and_order_preserving(monkeypatch):
    ds = TinyWindows()
    reads = []
    ids = [2, 0, 3, 1]
    src = p.GroupedWindows(ds)

    def decode(meta):
        mask = np.array(meta['image_valid'])
        reads.extend(meta['K'][mask])
        return np.where(mask, meta['K'], -99).reshape(2, 1)

    monkeypatch.setitem(p.windows.window, 'load_rgb', decode)
    for repeat in (1, 2):
        rows = src.__getitems__(ids)
        assert len(reads) == 5*repeat
        assert len(ds.loads) == 8*repeat
        assert sorted(reads) == sorted(list(range(1, 6))*repeat)
        for i, row in zip(ids, rows):
            t = ds.indices[i]
            assert row['token'] == ds.tokens[i]
            assert row['rgb'].flatten().tolist() == [t-1, t]
            assert row['gt'].tolist() == list(range(t, t+5))
            assert row['lidar_path'] == str(t)


def test_detached_history_is_not_an_alias_or_a_second_gradient():
    now = torch.randn(4, 5, requires_grad=True)
    separate = torch.randn(2, 5, requires_grad=True)
    for parents in [(2, -1, -1, 1), (-1, 0, -1, 2)]:
        old = p.history(now, separate, parents)
        assert not old.requires_grad
        assert torch.equal(old[[i for i, j in enumerate(parents) if j == -1]], separate)
        assert torch.equal(old[[i for i, j in enumerate(parents) if j >= 0]],
                           now[[j for j in parents if j >= 0]])
        assert old.data_ptr() != now.data_ptr()



class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(.4))

    def encode(self, x, return_scales=False):
        return x*self.scale


class TinySpatial(nn.Module):
    variant = p.train.BASE_MODEL

    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm2d(1)
        self.calls = []

    def forward_frame(self, feat, prior, points, batch_size, return_aux):
        self.calls.append((batch_size, self.training, self.norm.training))
        x = self.norm(feat.reshape(batch_size, 6, 3, 5).mean(1, keepdim=True))
        return x, None, None, None


class TinyStudent(p.Student):
    def __init__(self, ds, mode):
        nn.Module.__init__(self)
        self.encoder = TinyEncoder()
        self.spatial = TinySpatial()
        self.checkpointing = False
        self.register_buffer('weights', torch.ones(18))
        self.use_history = True
        self.projector = ds
        self.configure(mode, 0)
        self.train()

    def _losses(self, inputs, target, current, dp, aux, previous):
        assert not previous.requires_grad and current.requires_grad
        self.now = current.detach().clone()
        self.old = previous.detach().clone()
        return dict(loss_pair=(current + previous*.2).square().mean())


def small_batch(ds):
    y = torch.randn(5, 6, 1, 3, 5)
    return dict(token=ds.tokens[:4], rgb=torch.stack([y[:-1], y[1:]], 1),
                K=torch.ones(4, 2), s2e=torch.ones(4, 2))


def mock_input(batch, device, training):
    assert training
    def frame(t):
        rgb = batch['rgb'][:, t].flatten(0, 1)
        return p.adapter.SpatialFrame(rgb, rgb[:, 0], None)
    return SimpleNamespace(history_rows=(0, 1, 2, 3), current=frame(1), previous=frame(0))


def test_training_gradient_and_causality(monkeypatch):
    monkeypatch.setattr(p.adapter, 'prepare_inputs', mock_input)
    monkeypatch.setattr(p.adapter, 'prepare_targets', lambda *args: None)
    ds = TinyWindows()
    direct, reuse = [TinyStudent(ds, mode) for mode in ('chain_sync', 'chain_reuse')]
    batch = small_batch(ds)
    for model in (direct, reuse):
        result = model.train_step(batch)
        assert model.active_mask is None
        result['loss'].backward()
        assert model.spatial.norm.num_batches_tracked == 0
    assert direct.spatial.calls == [(4, False, False), (4, True, False)]
    assert reuse.spatial.calls == [(1, False, False), (4, True, False)]
    assert torch.equal(direct.old, reuse.old) and torch.equal(direct.now, reuse.now)
    for a, b in zip(direct.parameters(), reuse.parameters()):
        assert a.grad is not None and a.grad.abs().sum() and torch.equal(a.grad, b.grad)
    # Change only a later RGB frame. Earlier rows and all past predictions
    # must stay fixed even though they share the current spatial batch.
    batch['rgb'][3, 1] += 10
    changed = TinyStudent(ds, 'chain_reuse')
    changed.train_step(batch)
    assert torch.equal(changed.old, reuse.old)
    assert torch.equal(changed.now[:3], reuse.now[:3])
    assert not torch.equal(changed.now[3], reuse.now[3])


@pytest.mark.parametrize('field', ('rgb', 'K', 's2e'))
def test_prevent_reuse_of_a_different_observation(field):
    ds = TinyWindows()
    batch = small_batch(ds)
    batch[field][1, 0] += 1
    model = TinyStudent(ds, 'chain_reuse')
    with pytest.raises(ValueError, match='Different observations'):
        model.train_step(batch)
    assert model.active_mask is None
    with pytest.raises(ValueError, match='separate'):
        model.eval()(return_loss=False, **batch)


def test_isolated_trainer_replay_and_signatures(tmp_path, monkeypatch):
    run = entry.runner()
    with pytest.raises(ValueError):
        v175.recipe('pairs_reuse')
    ds = TinyWindows((5, 5))
    args = SimpleNamespace(mode='pairs_reuse', batch=4, version='tiny', seed=0, init='mini', epochs=2)
    monkeypatch.setattr(run, 'check_mini_start', lambda *args: None)
    val = TinyWindows((2,))
    sig = run.identity(args, ds, val, {})
    plan = run.batches(10, 0, 0, 4)
    assert plan == p.batches(ds, 'pairs_reuse', 0, 0)
    assert plan != v175.batches(10, 0, 0, 4)
    plan[0].reverse()
    assert run.batches(10, 0, 0, 4) != plan
    assert sig['version'] == 'v191' and sig['reuse'] and sig['sync']
    args.mode = 'pairs_sync'
    control = run.identity(args, ds, val, {})
    assert not control['reuse'] and sig['batch_order_sha256'] == control['batch_order_sha256']

    def create():
        net = nn.Linear(1, 1)
        opt = torch.optim.AdamW(net.parameters(), lr=.01)
        return net, opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6)

    def step(net, opt, lr, tokens):
        opt.zero_grad(set_to_none=True)
        net(torch.randn(len(tokens), 1)).square().mean().backward()
        opt.step()
        lr.step()
        for token in tokens:
            net.visits[token] = net.visits.get(token, 0)+1

    original, restored = create(), create()
    original[0].visits = {}
    first, second, _ = [[ds.tokens[i] for i in batch] for batch in run.batches(10, 0, 0, 4)]
    step(*original, first)
    state = dict(step=1, curves=[], stats={}, samples=4)
    run.checkpoint(tmp_path, control, state, *original)
    step(*original, second)
    with pytest.raises(ValueError, match='signature'):
        run.resume(tmp_path, sig, *restored, ds)
    assert run.resume(tmp_path, control, *restored, ds) == state
    step(*restored, second)
    assert original[0].visits == restored[0].visits
    for a, b in zip(original[0].parameters(), restored[0].parameters()):
        assert torch.equal(a, b)
    args.init = 'backbone'
    with pytest.raises(ValueError, match='calibrated'):
        run.identity(args, ds, val, {})
