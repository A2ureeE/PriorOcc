"""Separate front-end classification, depth support and assignment on held-out hits.

This evaluates the full ray BEFORE grid cropping, using a dense reference in
the diagnostic only. Compare q(c|d) against the same model's *integrated*
p(c), not against potentially inconsistent s_vis. Each supported quadrant
casts one vote, multiple hits per pixel are allowed. No future information.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.priorocc_surface_pairs import quadrant_hits


def ray_distributions(layer, logits, features):
    dp, sv, alpha, u, v = layer.forward_marginal(logits, features)
    n, d, h, w = dp.shape
    i = torch.arange(dp.numel(), device=dp.device)
    cam, bin_id, cell = i // (d*h*w), i // (h*w) % d, i % (h*w)
    q = layer.compute_live_joint_q(sv, None, alpha, u, v, cam, bin_id,
                                   cam*h*w+cell, cell, d, h*w)
    q = q.view(n, d, h*w, -1).transpose(1, 2).reshape(n*h*w, d, -1)
    def flatten(x):
        return x.movedim(1, -1).reshape(n*h*w, -1)
    prob = flatten(dp)
    marginal = torch.bmm(prob.unsqueeze(1), q).squeeze(1)
    return flatten(logits.softmax(1)), prob, flatten(sv.softmax(1)), q, marginal


def statistics(pred, depth, classes):
    """Summed per-class sufficient statistics. Log differences are in nats."""
    base, prob, visual, q, marginal = pred
    ray, pixel = (classes >= 0).nonzero(as_tuple=True)
    label = classes[ray, pixel]
    d = depth[ray, pixel]
    semantic = marginal[pixel]
    cond = q[pixel, d]
    prior = visual[pixel]
    def logp(x):
        return x.clamp_min(1e-30).log()
    def ce(x):
        return -logp(x.gather(1, label[:, None]).squeeze(1))
    depth_ce = -logp(prob[pixel, d])
    marginal_ce, conditional_ce = ce(semantic), ce(cond)
    mixed = ((classes[:,pixel] >= 0) & (classes[:,pixel] != label[None]) &
             (depth[:,pixel] != d[None])).any(0)
    values = dict(count=torch.ones_like(depth_ce),
                  visual_hits=prior.argmax(1)==label,
                  marginal_hits=semantic.argmax(1)==label,
                  conditional_hits=cond.argmax(1)==label,
                  visual_tv=.5*(prior-semantic).abs().sum(1),
                  depth_tv=.5*(prob-base).abs().sum(1)[pixel],
                  visual_nll=ce(prior), marginal_nll=marginal_ce,
                  conditional_nll=conditional_ce, depth_nll=depth_ce,
                  joint_nll=depth_ce+conditional_ce,
                  gain_class_given_depth=marginal_ce-conditional_ce,
                  gain_depth=-logp(base[pixel,d])-depth_ce)
    rows = torch.stack(list(values.values()), 1).double()
    accum = rows.new_zeros((2*visual.size(1), rows.size(1)))
    accum.index_add_(0, label+mixed.long()*visual.size(1), rows)
    return list(values), accum.view(2, visual.size(1), -1)


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    pack, _, ids, gt, visible = bench.load_mini(args.cache, 5)
    if 'segs' in pack or len(set(p.stem for p in args.checkpoints)) != len(args.checkpoints):
        raise ValueError('Need the matched RGB-only cache and unique checkpoints')
    models, hashes = {}, {}
    for ckpt in args.checkpoints:
        bench.verify_fold(ckpt, 5)
        name = ckpt.stem.rsplit('_',1)[0]
        if name not in bench.STUDENT_VARIANTS:
            raise ValueError(name)
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
        models[ckpt.stem] = model.cuda().eval()
        hashes[ckpt.stem] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    sums = {}
    for i in ids:
        scene = pack['scenes'][i]
        points = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
        feat = pack['feats'][i].float().cuda()
        targets = quadrant_hits(points,gt[i].cuda(),visible[i].cuda(),bench.GRID_CFG)
        for name, model in models.items():
            raw = model.depth_conv(feat)
            pred = ray_distributions(model.lifter,raw[:,:bench.D_BINS],raw[:,bench.D_BINS:])
            columns, rows = statistics(pred,*targets)
            sums[name,scene] = sums.get((name,scene),0) + rows
            del pred
    with args.out.open('x',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['model','checkpoint_sha256','scene','mixed','class',*columns])
        for (name,scene), a in sums.items():
            if not torch.isfinite(a).all():
                raise ValueError(name)
            for mixed, arr in enumerate(a.tolist()):
                for k, row in enumerate(arr):
                    w.writerow([name,hashes[name],scene,mixed,k,*row])
    for name in models:
        a = sum(m for (n,s),m in sums.items() if n==name)
        for subset,x in [('all',a.sum((0,1))),('mixed',a[1].sum(0)),('ped',a[:,7].sum(0))]:
            print(name,subset,int(x[0]),dict(zip(columns[1:],(x[1:]/x[0]).tolist())))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',type=Path,nargs='+')
    parser.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args())
