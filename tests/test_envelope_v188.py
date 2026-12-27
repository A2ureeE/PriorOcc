"""Independent CPU stress checks for v188 fixed_flux bounds.

Run with pytest for the synthetic formula and interpreted-kernel suite.
For the optional paired v150 training-window replay, run
python -B tests/test_envelope_v188.py /path/to/nuscenes.
"""
import os
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    os.environ.update(TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.eval import certified_v188 as cert, train_camera_mini as train


def model(seed, scale):
    torch.manual_seed(seed)
    h = train.fp.PathHead('flux')
    h.occupancy = train.fp.PathHead('dual')
    with torch.no_grad():
        for p in h.parameters():
            p.normal_(std=scale)
            p.clamp_(-2., 2.)
    return h.eval()


def per_source(p, s, g, lam):
    """Scalar envelope for every possible competitor, independently of the GPU layout."""
    gate = p*g[0, 40:58]
    occupied, top = gate[..., :17].max(-1)
    selected = p.gather(-1, top[..., None]).squeeze(-1)
    bound = p[..., :17]*s[0, 40:57]*(p[..., :17]*lam).exp()
    cap = bound.scatter(-1, top[..., None], 0.).amax(-1)
    return top, selected, gate[..., 17]-occupied, cap


def compare(x, k, h, params):
    s, g, lam = params
    p = x.float()/x.float().sum(-1, keepdim=True).clamp_min(1.e-8)
    top, peak, gap, cap = per_source(p, s, g, lam)
    label = top[:, 0]
    valid = x.float().sum(-1)>0
    match = label[:, None] == top
    gate = peak*g[0, 40+top]
    occ_lower = -gap-gate*(~match)
    free = (gap*g[k, :4]).sum(1) > 2.e-5
    occupied = (occ_lower*g[k, :4]).sum(1) > 2.e-5

    # Every missing candidate has two independent upper bounds. Check
    # the interval directly against the original normalized source values.
    upper = torch.minimum(gate/g[k, 40+label, None], cap/s[k, 40+label, None]).clamp_max(1.)
    lo = peak*match
    hi = torch.where(match, peak, upper)
    exact = p.gather(2, label[:, None, None].expand(-1, 4, 1)).squeeze(-1)
    assert (lo <= exact+1.e-6).all() and (hi+1.e-6 >= exact).all()

    # Use k-specific class factors, including actual signed changes, to
    # independently compare the rival envelope with all 16 competitors.
    rivals = torch.maximum(cap, (~match)*peak*s[k, 40+top]*(peak*lam[top]).exp())
    envelope = (rivals*s[k, :4]).sum(1)
    scores = torch.zeros(len(x), 17)
    lower = torch.zeros(len(x))
    for i, j, a, d in ((0, 1, 4, 58), (2, 3, 22, 76)):
        present = valid[:, i] & valid[:, j]
        z = (p[:, i, :17]-p[:, j, :17])*present[:, None]
        mult = (s[k, a:a+17]*z.abs()+s[k, d:d+17]*z).exp()
        scores += (p[:, i, :17]*s[k, i]+p[:, j, :17]*s[k, j])*mult
        left, right = lo[:, i]-hi[:, j], hi[:, i]-lo[:, j]
        corners = torch.stack((left, right, torch.zeros_like(left).clamp(min=left, max=right)), 1)
        cost = s[k, a+label, None]*corners.abs()+s[k, d+label, None]*corners
        floor = (1.+.25*cost.amin(1)*present).clamp_min(0.).pow(4)
        lower += floor*(lo[:, i]*s[k, i]+lo[:, j]*s[k, j])
    lower *= s[k, 40+label]
    scores *= s[k, 40:57]
    truth = scores.gather(1, label[:, None]).flatten()
    rival = scores.scatter(1, label[:, None], 0.).amax(1)
    assert (lower <= truth*1.00001+2.e-6).all()
    assert (rival <= envelope*1.00001+2.e-6).all()

    hit = occupied & valid[:, 0] & (lower > envelope*1.0001+2.e-5)
    gold = h.decide(torch.cat((x, x[:, :2]), 1), k)
    assert not (free & hit).any()
    assert (gold[free] == 17).all()
    assert torch.equal(gold[hit], label[hit])
    return torch.stack((free.sum(), hit.sum(), (~(free | hit)).sum()))


def observations(seed):
    rng = torch.Generator().manual_seed(seed)
    n = 4096
    scale = torch.tensor([.0, .25, 1., 3., 10., 22., 4., 2.]).repeat(n//8)
    x = (torch.randn(n, 4, 18, generator=rng)*scale[:, None, None]).softmax(-1).half()
    # Different combinations of missing A/B, including exactly one missing.
    x[::5, 0] = 0
    x[::7, 1] = 0
    # Repeated near-ties and almost saturated FP16 values.
    x[0] = 0
    x[0, :, [2, 17]] = .5
    x[1] = 0
    x[1, :, [11, 15]] = .5
    x[2:4] = 0
    x[2, :, 11] = 1
    x[3, :, 17] = 1
    return x


@pytest.mark.parametrize('seed,scale', [(1, 0.), (17, .45), (38, .92), (54, 1.45)])
@torch.inference_mode()
def test_fp16_enclosure_and_complete_cpu_decision(seed, scale):
    h = model(seed, scale)
    s, g, lam = cert.prepare(cert.full.prepare(h))
    x = observations(seed)
    assert torch.isfinite(lam).all() and (lam >= 0).all()
    stats = torch.stack([compare(x, k, h, (s, g, lam)) for k in range(5)])
    assert (stats.sum(1) == len(x)).all()
    assert (stats.sum(0) > 0).all()


def test_gate_tie_is_not_evidence_for_free():
    params = cert.prepare(cert.full.prepare(model(1, 0.)))
    x = observations(0).float()
    _, _, d, _ = per_source(x, *params)
    assert (d[0] == 0).all() and (d[2] < 0).all() and (d[3] > 0).all()


def interpreted(h, pair, maps):
    """Execute the actual Triton source, using its CPU interpreter."""
    assert os.environ.get('TRITON_INTERPRET') == '1'
    z, n = 16, len(pair[0])
    assert tuple(maps.shape) == (5, 3, n//z)
    s, g, lam = cert.prepare(cert.full.prepare(h))
    gold = torch.full((5, n), 255, dtype=torch.uint8)
    unused = torch.zeros(1)
    blocks = (n+63)//64
    cert.full._paths[(blocks, 5)](*pair, maps, s, g, unused, unused, gold, n, z, 64, 2, False, True)
    assert (gold <= 17).all()
    for joint in (False, True):
        samples = [torch.empty(n, 4 if joint else 1) for _ in pair]
        for x, record in zip(pair, samples):
            cert._describe[(blocks,)](x, g, s, lam, record, n, joint, 64)
            t, p, d, cap = per_source(x.float()/x.float().sum(1, keepdim=True), s, g, lam)
            target = torch.stack([d, t.float(), p, cap], 1) if joint else d[:, None]
            torch.testing.assert_close(record, target, atol=1.e-6, rtol=4.e-5)
        work = torch.full((5, n), -1, dtype=torch.int32)
        counts = torch.zeros(5, dtype=torch.int32)
        labels = torch.full_like(gold, 255)
        cert._screen[((n+127)//128, 5)](*samples, maps, s, g, lam, labels, work, counts, n, z, joint, 128)
        for k, length in enumerate(counts.tolist()):
            assert 0 <= length <= n
            ids = work[k, :length].long()
            assert ((ids >= 0) & (ids < n)).all() and len(ids.unique()) == length
            assert (work[k, length:] == -1).all()
            certified = torch.ones(n, dtype=torch.bool)
            certified[ids] = False
            assert torch.equal(labels[k, certified], gold[k, certified])
        # Poison all unresolved labels so a missing write is always observable.
        for k, length in enumerate(counts.tolist()):
            labels[k, work[k, :length].long()] = 255
        cert._complete[(blocks, 5)](*pair, maps, s, g, labels, work, counts, n, z, 64)
        assert torch.equal(labels, gold)
        print('interpreted', joint, 'positions', gold.numel(), 'pending', counts.tolist())
    return gold


@torch.inference_mode()
def synthetic():
    h = model(40, .8)
    x = observations(82)[:208]
    pair = (x[:, 3].contiguous(), x[:, 2].contiguous())
    maps = torch.randint(-1, 13, (5, 3, 13), dtype=torch.int32)
    maps[0, 0] = torch.arange(13)
    maps[1, :2, :2] = -1
    maps[2, 0, :] = -1
    maps[3, 1, :] = -1
    interpreted(h, pair, maps)
    h = model(1, 0.)
    for label in ('free', 'tie'):
        x = torch.zeros((48, 18), dtype=torch.float16)
        x[:, 17] = 1.
        if label == 'tie':
            x[:, [4, 17]] = .5
        y = interpreted(h, (x, x.clone()), torch.arange(3, dtype=torch.int32).repeat(5, 3, 1))
        assert (y == (17 if label == 'free' else 4)).all()
    assert not torch.cuda.is_initialized()


def test_interpreted_kernels_without_gpu():
    # The interpreter must be enabled before importing Triton. Isolate it
    # from the process that may run real CUDA tests in the same suite.
    env = dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1',
               MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve())], cwd=ROOT, env=env, check=True)


@torch.inference_mode()
def real_pairs(root):
    """Optional replay. Include every source of each sampled XY location, preserving z."""
    from tools.eval import structure_v185 as base
    base.windows.worker_init(0)
    ds, _ = base.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    sample = base.anchors(ds)[0]
    x, digest = base.inputs(ds, sample)
    fp = train.fp
    motion = fp.ego_motion.extrapolate(x.prev2cur[0], x.gaps[0], 'acceleration')
    tables = torch.stack([fp.indices(motion, k, 200, 200, 'cpu') for k in range(5)])
    chosen = torch.randperm(40000, generator=torch.Generator().manual_seed(188))[:12]
    selected = (16*chosen[:, None]+torch.arange(16)).flatten()
    origins = tables[:, chosen, :2].long()
    columns = torch.cat((chosen, origins[origins >= 0])).unique()
    lookup = torch.full((40001,), -1, dtype=torch.int32)
    lookup[columns] = torch.arange(len(columns), dtype=torch.int32)
    # Filler columns are only present to provide history. Use identity maps there.
    maps = torch.arange(len(columns), dtype=torch.int32).repeat(5, 3, 1)
    maps[:, :2, lookup[chosen].long()] = lookup[origins].transpose(1, 2)
    for seed in (0, 1):
        core, checkpoint = base.source(ds, seed)
        pair = tuple(core._frame(frame, False)[0][0].softmax(-1).half().contiguous()
                     for frame in (x.previous, x.current))
        packed = tuple(p.view(-1, 16, 18)[columns].reshape(-1, 18) for p in pair)
        output = interpreted(core.head, packed, maps).view(5, -1, 16)[:, lookup[chosen].long()]
        direct = torch.stack([core.head.decide(fp.query(pair, tables[k], selected), k)
                              for k in range(5)]).byte().view_as(output)
        assert torch.equal(output, direct)
        print('real', seed, ds.tokens[sample], checkpoint, digest, int(output.numel()), 'matched')
        del core, pair, packed
    assert not torch.cuda.is_initialized()


if __name__ == '__main__':
    torch.set_num_threads(1)
    if len(sys.argv) == 1:
        synthetic()
    else:
        real_pairs(Path(sys.argv[1]))
