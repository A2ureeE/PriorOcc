"""Compare dense and fused MAP on identical, real causal three-frame windows.

Time the head only from three contiguous probability volumes and two observed
deltas, including the index calculation. Excludes the image and 3D model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_semantic_transport as tr
from tools.eval import transport_kernel as fast
from tools.eval.forecast_semantic_risk import Head


def reference(head, frames, poses):
    out = []
    for k in range(5):
        ix = tr.index_map(poses,k,*frames[0].shape[:2],frames[0].device)
        x = tr.gather(frames, ix)
        out.append(head(x,k).argmax(1).byte().reshape(frames[0].shape[:3]))
        del x
    return torch.stack(out)


def measure(fn, *args):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    y = fn(*args)
    torch.cuda.synchronize()
    return y, (time.perf_counter_ns()-start)/1e6, (torch.cuda.max_memory_allocated()-before)/2**20


def compare_map(poses, nx, ny):
    a = fast.index_maps(poses,nx,ny,'cuda')
    b = torch.stack([tr.index_map(poses,k,nx,ny,'cuda').T for k in range(5)])
    torch.testing.assert_close(a,b,rtol=0,atol=0)


def check_scores(head, frames, poses, pred, ref):
    """FP16 input ties can break differently after reordering the FP32 sum."""
    worst = 0.
    for k in range(5):
        diff = (pred[k]!=ref[k]).flatten().nonzero().flatten()
        if not len(diff):
            continue
        ix = tr.index_map(poses,k,*frames[0].shape[:2],frames[0].device)
        probs = head(tr.gather(frames,ix,diff),k)
        idx = pred[k].flatten()[diff].long()
        gap = probs.max(1).values-probs.gather(1,idx[:,None]).flatten()
        if not torch.isfinite(gap).all() or gap.max() > 1e-6:
            raise AssertionError(f'Wrong winner at horizon {k}, probability gap {gap.max()}')
        worst = max(worst,gap.max().item())
    return worst


@torch.no_grad()
def smoke():
    torch.manual_seed(12)
    a = .15
    poses = np.repeat(np.eye(4)[None],2,axis=0)
    poses[0,:2,:2] = [[np.cos(a), -np.sin(a)],[np.sin(a), np.cos(a)]]
    poses[1,0,3] = .83
    compare_map(poses,21,19)
    frames = tuple(torch.rand(21,19,3,18,device='cuda').softmax(-1).half() for _ in range(3))
    for method in ['blind','semantic','uncertainty']:
        risk = None
        if method == 'uncertainty':
            head = Head(torch.randn(5,4).softmax(1),True).cuda()
            risk = torch.stack([head.risk.bias.normal_(),head.risk.conflict.normal_()])
        else:
            head = tr.Transport(method).cuda()
            head.routes.normal_()
        lookup = fast.prepare(head)
        for length in (1,2,3):
            subset = tuple(torch.zeros_like(x) if i<3-length else x for i,x in enumerate(frames))
            pred = fast.predict(frames, poses, lookup, length, risk)
            ref = reference(head,subset,poses)
            check_scores(head,subset,poses,pred,ref)
    print('Verified rotated, cropped, non-square grids and cold starts',flush=True)


@torch.no_grad()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    smoke()
    if args.smoke:
        return
    bench = tr.bench
    meta = json.loads(args.routes.read_text())
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Wrong 3D weights for routes')
    bench.verify_fold(args.checkpoint, meta['fold'])
    pack, _, va, _, _ = bench.load_mini(args.cache, meta['fold'])
    scenes, anchors = tr.fc.chronology(pack,va)
    data = meta['routes'][args.method]
    risk = None
    if isinstance(data,dict):
        head = Head(torch.tensor(data['weights']),True).eval().cuda()
        head.risk.bias.copy_(torch.tensor(data['bias']))
        head.risk.conflict.copy_(torch.tensor(data['conflict']))
        risk = torch.stack([head.risk.bias,head.risk.conflict])
    else:
        head = tr.Transport(args.method).eval().cuda()
        head.routes.copy_(torch.tensor(data))
    lookup = fast.prepare(head)
    model = bench.RealV7BenchModel(meta['model'],pack['depth_w'],pack['depth_b'])
    model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    model.eval().cuda()
    rows = []
    for j, frames, poses in tr.stream(model,pack,va,anchors):
        frames = tuple(x.contiguous() for x in frames)
        compare_map(poses,*frames[0].shape[:2])
        if not rows:
            fast.predict(frames,poses,lookup,3,risk)
            reference(head,frames,poses)
        if j%2:
            ref, r, rm = measure(reference,head,frames,poses)
        y, t, m = measure(fast.predict,frames,poses,lookup,3,risk)
        if not j%2:
            ref, r, rm = measure(reference,head,frames,poses)
        changed = (y!=ref).sum().item()
        gap = check_scores(head,frames,poses,y,ref) if changed else 0.
        rows.append(dict(checkpoint=args.checkpoint.stem,method=args.method,scene=scenes[j],anchor=va[j],
                         changed=changed,max_gap=gap,voxels=ref.numel(),reference_ms=r,fast_ms=t,
                         reference_peak_mib=rm,fast_peak_mib=m))
        if changed > 0.0001 * y.numel():
            raise ValueError(f'Excessive changed labels {changed}')
        del ref,y
    with args.out.open('x',newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for key in ('reference_ms','fast_ms','reference_peak_mib','fast_peak_mib'):
        print(key, np.percentile([r[key] for r in rows[5:]], [50,90,100]))
    print('Changed',sum(r['changed'] for r in rows),'of',sum(r['voxels'] for r in rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--routes',type=Path)
    ap.add_argument('--method',choices=('blind','semantic','uncertainty','calibrated'),default='semantic')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--cache',type=Path,default=tr.bench.CACHE_FILE)
    args = ap.parse_args()
    if not args.smoke and not (args.checkpoint and args.routes and args.out):
        ap.error('Supply --checkpoint --routes and --out')
    run(args)
