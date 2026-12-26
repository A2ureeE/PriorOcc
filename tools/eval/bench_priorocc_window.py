"""Single-optimizer multi-scene 3D + sampled four-step training check.

Compares actual RGB training with and without offline semantic targets. The
current image path has gradients, the previous image path is stop-gradient.
Two past pose increments span three keyframes. No future RGB or pose input.
Optional PNG histograms and offsets are cached inputs. Their transfer and
mapping are timed, but no online segmentation or PNG generation is included.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp
from tools.eval.fit_prior_decisions import routed_loss
from tools.eval import arrival_head as ah
from tools.eval import check_priorocc_v7_images as images

bench = fp.tr.bench
MODES = ('offline_3d', 'offline_4d', 'surface_4d', 'pillar_4d', 'fixed_4d')
WINDOW_STUDENTS = (tuple(v for v in bench.SURFACE_STUDENTS if v not in bench.TRAIN_AUX)
                   + bench.PNG_STUDENTS + bench.SCALE_STUDENTS + bench.V9_TEACHER)


def semantic_protocol(variant):
    if variant not in WINDOW_STUDENTS + ('Real_v8_pair',):
        raise ValueError('Unsupported window student')
    external = variant in bench.PRIOR_INPUTS
    layout = variant in bench.LAYOUT_STUDENTS
    target = 'legacy_png' if variant == 'Real_v8_pair' else 'visible_surface'
    proxy = variant.rsplit('_',1)[1] if variant in bench.PROXY_STUDENTS else 'plain'
    shifted = 'rigid_2' if proxy=='global' else 'ground_2'
    return dict(model_input='rgb_cached_png_layout' if layout else 'rgb_cached_png' if external else 'rgb',
                prior_channels=51 if layout else 17 if external else 0,
                camera_target=('quadrant_teacher' if variant in bench.SCALE_TEACHER else
                               'conditional_' + variant.rsplit('_',1)[1] if variant in bench.V9_TEACHER else
                               'quadrant_surface' if variant in bench.SCALE_STUDENTS else
                               variant.rsplit('_',1)[1] if variant in bench.CAMERA_STUDENTS else 'none'),
                classification_target=('mapped_png' if variant in bench.PNG_TARGETS else
                                       shifted if proxy in bench.physical_surface.SURFACE else target),
                joint_target=('first_' + variant.rsplit('_',1)[1] if variant in bench.FIRST_STUDENTS else
                              shifted if proxy in bench.physical_surface.MASS else target),
                online_segmentation=False,
                prior_augmentation='current_per_anchor_history_clean' if external else 'none')


def prepare_cache(pack, variant):
    """Drop frozen RGB features and every unused source of segmentation."""
    policy = semantic_protocol(variant)
    pack.pop('feats', None)
    pack.pop('scales',None)
    if variant not in bench.SCALE_TEACHER:
        pack.pop('subcell_labels',None)
    elif 'subcell_labels' not in pack:
        raise ValueError('Missing train-only quadrant supervision')
    if policy['prior_channels'] != 51:
        pack.pop('layout', None)
    if (not policy['prior_channels'] and policy['classification_target'] == 'visible_surface'
            and variant not in bench.CAMERA_STUDENTS[1:] + bench.V9_TEACHER):
        pack.pop('segs', None)
        return
    shape = (len(pack['scenes']), 6, 17, bench.FH, bench.FW)
    if 'segs' not in pack or tuple(pack['segs'].shape) != shape:
        raise ValueError('Expected matching six-view PNG histograms, e.g. mini_aligned.pt')
    if policy['prior_channels'] == 51:
        if 'layout' not in pack or tuple(pack['layout'].shape) != (*shape[:2], *shape[3:], 2, 17):
            raise ValueError('Expected matching class offsets from v98_inputs.json')


def semantic_batch(net, pack, batch, offset, device):
    """Return input, clean auxiliary PNG target (if used), augmentation and transfer bytes.

    Flatten only batch and view axes. For a 51-channel input each corruption
    moves the histogram and both sets of first moments together. A local RNG
    keeps this single-pass benchmark invariant to batch grouping and restart.
    """
    if offset not in (-1, 0):
        raise ValueError('Only current and previous frames are available')
    current = offset == 0
    if current and net.variant in bench.SCALE_TEACHER:
        teacher = torch.cat([pack['subcell_labels'][int(i)] for i in batch])
        if teacher.shape!=(6*len(batch),17,32,88) or teacher.dtype!=torch.uint8:
            raise ValueError('Expected per-view quadrant counts')
        return None,teacher.to(device),(),teacher.numel()*teacher.element_size()
    target = current and net.variant in bench.PNG_TARGETS + bench.CAMERA_STUDENTS[1:] + bench.V9_TEACHER + ('Real_v8_pair',)
    if not (net.requires_prior or target):
        return None, None, (), 0
    ids = [int(i) + offset for i in batch]
    if min(ids) < 0 or any(pack['scenes'][i] != pack['scenes'][j] for i, j in zip(batch, ids)):
        raise ValueError('Previous prior crosses a scene boundary')
    fields = ('segs', 'layout') if net.variant in bench.LAYOUT_STUDENTS else ('segs',)
    selected = {k: pack[k][ids].flatten(0, 1) for k in fields}
    if net.variant == 'Real_v8_pair':
        # Preserve the unfiltered historical offline supervision and transfer.
        q = selected['segs'].float().to(device)
        return None, q, (), q.numel() * q.element_size()
    size = sum(v.numel() * v.element_size() for v in selected.values())
    clean = bench.external_input(net, selected, slice(None), device)
    classification = clean[:, :17].clone() if target else None
    if not net.requires_prior:
        return None, classification, (), size
    if not current:
        return clean, None, ('clean',) * len(ids), size
    priors, kinds = [], []
    for i, q in zip(ids, clean.chunk(len(ids))):
        augmented, kind = bench._augment_prior_train(
            q.reshape(-1, 17, *q.shape[2:]), np.random.default_rng([97, i]))
        priors.append(augmented.reshape_as(q))
        kinds.append(kind)
    return torch.cat(priors), classification, tuple(kinds), size


def training_targets(variant, classification, pts, gt, mask):
    """PNG classification never replaces surface support on v9.7/v9.8."""
    if (classification is not None) != (variant in bench.PNG_TARGETS + ('Real_v8_pair',)):
        raise ValueError('Inconsistent PNG classification supervision')
    if variant == 'Real_v8_pair':
        pairs = bench.surface.surface_pairs(pts, gt, mask, bench.GRID_CFG)
        return classification, classification, pairs
    q, pairs = bench.surface.surface_targets(pts, gt, mask, bench.GRID_CFG)
    return q, q if classification is None else classification, pairs


def selected_votes(current, previous, maps, selected):
    """Gather at training targets BEFORE softmax, using both registered and local histories.

    current/previous are B,X,Y,Z,C. maps is B,T,3,X*Y. selected is B,T,Q.
    Return the four inputs of the flux head in time-major order.
    """
    b, nx, ny, nz, c = current.shape
    if (maps.shape != (b, selected.size(1), 3, nx*ny) or selected.size(0) != b or
            current.shape != previous.shape):
        raise ValueError('Inconsistent batched forecast inputs')
    xy, z = selected // nz, selected % nz
    bi = torch.arange(b, device=xy.device)[:,None,None]
    def get(tensor, slot):
        site = maps[:,:,slot].gather(2, xy)
        coord = torch.stack([site.clamp_min(0), xy], -1)
        values = tensor[bi[...,None], coord//ny, coord%ny, z[...,None]].float().softmax(-1)
        return values[...,0,:]*(site>=0)[...,None], values[...,1,:]
    a, c0 = get(current, 0)
    b0, d = get(previous, 1)
    return torch.stack([a,b0,c0,d], 3).transpose(0,1).reshape(selected.size(1), -1, 4, c)


def pillar_values(head,current,previous,maps,selected,recompute):
    """Register history at t=0. Move only the selected readouts to future sites."""
    def features(y,h):
        return ah.features((h.float().softmax(-1).half(),y.float().softmax(-1).half()),maps[:,0,1])
    x = (checkpoint(features,current,previous,use_reentrant=False) if recompute
         else features(current,previous))
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=x.is_cuda):
        delta = head.update(x)
    source = maps[:,:,0].gather(2,selected//16)
    values = ah.select(delta,source,selected%16)
    return values.transpose(0,1).reshape(selected.size(1),-1,18)


def temporal_loss(head, votes, target, pillar=None, objective='independent'):
    if head.mode not in ('flux','dual') or hasattr(head,'update')!=(pillar is not None):
        raise ValueError('Expected flux or dual and compatible updates')
    if not hasattr(head,'occupancy') and objective != 'independent':
        raise ValueError('A routed objective requires both heads')
    labels = target.transpose(0,1).reshape(len(votes), -1)
    losses = []
    for k, x in enumerate(votes):
        # E/F are exclusive to contrast. Neither sampled head uses them.
        paths = torch.cat([x, x[:,:2]],1)
        pred = head(paths,k,pillar=None if pillar is None else pillar[k])
        if hasattr(head,'occupancy'):
            # Train the same dual and flux readouts that fixed_flux combines
            # at inference, sharing the decoded frames and selected votes.
            losses.append(routed_loss(pred,head.occupancy(paths,k),labels[k],objective))
        else:
            losses.append(fp.tr.objective(pred, labels[k]))
    return torch.stack(losses).mean()


def samples(ids, labels, masks, count):
    # Independent, reproducible draws for every anchor and step across B=1/2/4.
    indices, targets = [], []
    for a in ids:
        rng = np.random.default_rng(311+a)
        for k in range(5):
            gt = labels[a+k].numpy().ravel()
            valid = np.flatnonzero(masks[a+k].numpy().ravel() & (gt < 18))
            sel = rng.choice(valid, count, replace=False)
            indices.append(sel)
            targets.append(gt[sel])
    return tuple(torch.from_numpy(np.stack(arr)).long().view(len(ids),5,count).cuda()
                 for arr in (indices, targets))


def paths(ids, pack, times):
    from tools.eval.transport_kernel import index_maps
    tables = []
    for a in ids:
        poses = pack['prev2cur'][a-1:a+1].numpy()
        gaps = np.diff(times[a-2:a+1])
        forecast = fp.ego_motion.predict(poses, gaps, 'acceleration')
        tables.append(index_maps(poses, bench.NX, bench.NY, 'cuda', forecast))
    return torch.stack(tables)


def step(args, batch, data, modules, pending=None):
    pack, records, times, labels, masks, weights = data
    encoder, net, head, opt, params = modules
    size = len(batch)
    opt.zero_grad(set_to_none=True)

    def frame(offset):
        idx = [i+offset for i in batch]
        rgb = torch.cat([images.pixels(records[i]) if pending is None else pending[i].result()
                         for i in idx])
        return (images.normalized(rgb, 'cuda'),
                bench.make_frustum_ego(pack['s2e'][idx].flatten(0,1),pack['K'][idx].flatten(0,1),'cuda'))

    torch.cuda.synchronize()
    start = time.perf_counter()
    history_bytes = history_views = 0
    if head is not None:
        prev, prev_pts = frame(-1)
        prev_prior, _, _, history_bytes = semantic_batch(net, pack, batch, -1, 'cuda')
        history_views = len(prev)
        indices, targets = samples(batch, labels, masks, args.samples)
        table = paths(batch, pack, times)
    rgb, pts = frame(0)
    prior, classification, augmentations, current_bytes = semantic_batch(net, pack, batch, 0, 'cuda')
    if len(rgb) != 6 * size or (head is not None and history_views != 6 * size):
        raise ValueError('Expected a true batch of six-view observations per time step')
    gt = torch.stack([labels[i] for i in batch]).cuda()
    mask = torch.stack([masks[i] for i in batch]).cuda()
    lidar = pack['lidar_d'][batch].flatten(0,1).cuda()
    torch.cuda.synchronize()
    loaded = time.perf_counter()
    if head is not None:
        net.eval()
        with torch.no_grad():
            with torch.autocast('cuda',dtype=torch.bfloat16):
                feat = encoder(prev,return_scales=True) if hasattr(net,'subcell') else encoder(prev)
            history = net.forward_frame(feat, prev_prior, prev_pts, batch_size=size)[0].half()
        del prev, prev_pts, prev_prior, feat
    net.train()
    extra = dict(return_scales=True) if hasattr(net,'subcell') else {}
    with torch.autocast('cuda',dtype=torch.bfloat16):
        feat = (checkpoint(encoder.encode, rgb, use_reentrant=False,**extra) if args.recompute
                else encoder.encode(rgb,**extra))
    y, dp, aux, _ = net.forward_frame(feat, prior, pts, return_aux=True, batch_size=size)
    png = classification if net.variant in bench.CAMERA_STUDENTS + bench.V9_TEACHER else None
    if hasattr(net,'subcell'):
        q,pairs,hits = bench.surface.surface_targets(pts,gt,mask,bench.GRID_CFG,return_hits=True)
        subcell_labels,classification = classification,q
    elif net.variant in bench.FIRST_STUDENTS:
        q,pairs,hits = bench.surface.surface_targets(pts,gt,mask,bench.GRID_CFG,return_hits=True)
        classification = q
    else:
        q, classification, pairs = training_targets(
            net.variant, None if net.variant in bench.CAMERA_STUDENTS + bench.V9_TEACHER else classification, pts, gt, mask)
    occupied, classes = y[mask].float(), gt[mask].long()
    joint_gt,joint_mask = gt,mask
    if net.variant in bench.PROXY_STUDENTS[1:]:
        classification,pairs,q,joint_gt,joint_mask = bench.physical_surface.supervision(
            net.variant.rsplit('_',1)[1],pts,gt,mask,bench.GRID_CFG,q,pairs)
    if net.variant in bench.FIRST_STUDENTS:
        joint = bench.first_surface_joint.loss(dp,aux['joint'],hits,weights,net.variant.rsplit('_',1)[1])
    else:
        joint = bench.joint_support_loss(dp,pts,aux['joint'],None,q,joint_gt,joint_mask,weights)
    loss = F.cross_entropy(occupied,classes,weight=weights) + bench.conditional_log_iou(occupied,classes)
    if net.variant in bench.GEOMETRY_STUDENTS:
        loss = loss + bench.geometry_log_iou(occupied,classes,net.variant)
    loss = loss + .2*joint + .5*bench._depth_loss(dp,lidar)
    loss = loss + .2*bench.surface.pair_loss(aux['joint'],pairs,bench.D_BINS,bench.FH*bench.FW)
    loss = loss + net.net.compute_pvg_loss(aux['p_vg_log'],gt,mask,weight=.25)
    loss = loss + net.lifter.vis_2d_ce_loss(aux['s_vis_log'],classification,weight=.25)
    if net.variant in bench.V9_TEACHER:
        loss = loss + .25*bench.pv7.teacher_loss(aux['s_vis_log'], q, png, net.variant.rsplit('_',1)[1])
    if net.variant in bench.CAMERA_STUDENTS:
        camera = bench.pv7.camera_target(q,png,net.variant.rsplit('_',1)[1])
        loss = loss + net.lifter.vis_2d_ce_loss(aux['camera_logits'],camera,weight=.25)
    if hasattr(net,'subcell'):
        semantic,ownership = bench.subcell.supervision(*aux['subcell'],hits,subcell_labels)
        loss = loss + .25*semantic + .2*ownership
    loss = loss + bench.pv6.ray_project_3d_to_2d_geo_corr_loss(
        aux['s_vis_log'],y,dp,pts,bench.GRID_CFG,weight=.15)
    future = loss.new_zeros(())
    temporal_grad = future
    if head is not None:
        votes = selected_votes(y, history, table, indices)
        updates = (pillar_values(head,y,history,table,indices,args.recompute)
                   if hasattr(head,'update') else None)
        future = temporal_loss(head, votes, targets,updates,getattr(args,'objective','independent'))
        loss = loss + future
        del history, table, votes
    loss.backward()
    if any(p.grad is None for p in params):
        raise RuntimeError('Disconnected parameters')
    camera_grad = (net.camera_head.weight.grad.norm() if hasattr(net,'camera_head')
                   else future.new_zeros(()))
    if hasattr(net,'subcell'):
        camera_grad = net.subcell.labels.weight.grad.norm()
    if head is not None:
        temporal_grad = head.routes.grad[1:].norm()
    update_grad = (head.update.head[-1].weight.grad[ah.WIDTH:].norm()
                   if hasattr(head,'update') else future.new_zeros(()))
    norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
    stem = encoder.stem[0].weight.grad.norm()
    opt.step()
    torch.cuda.synchronize()
    end = time.perf_counter()
    if not (0 < float(loss.detach()) < float('inf') and float(stem)>0 and
            (not (hasattr(net,'camera_head') or hasattr(net,'subcell')) or float(camera_grad)>0) and
            (head is None or float(temporal_grad)>0) and
            (not hasattr(head,'update') or float(update_grad)>0)):
        raise RuntimeError('Invalid loss or gradients')
    return dict(anchors=' '.join(map(str,batch)), batch_windows=size, rgb_views=len(rgb)+history_views,
                camera_grad_before_clip=float(camera_grad),
                current_semantic_bytes=current_bytes, history_semantic_bytes=history_bytes,
                prior_augmentations=' '.join(augmentations), data_ms=(loaded-start)*1000,
                train_ms=(end-loaded)*1000, total_ms=(end-start)*1000, loss=float(loss.detach()),
                temporal_0_to_4=float(future.detach()), norm=float(norm), stem_grad=float(stem),
                future_grad=float(temporal_grad), update_grad=float(update_grad),
                allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def check_resume(args, data, modules, next_batch):
    """Roll back after one more step, then repeat it with serialized AdamW state."""
    encoder, net, head, opt, params = modules
    blocks = [encoder,net] + ([] if head is None else [head])
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    with tempfile.TemporaryFile(dir=args.out) as tmp:
        begin = time.perf_counter()
        torch.save(dict(models=[m.state_dict() for m in blocks], optimizer=opt.state_dict(),
                        next_batch=next_batch, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()),tmp)
        tmp.flush()
        saved = tmp.tell()
        save_s = time.perf_counter()-begin
        direct = step(args,next_batch,data,modules)
        ref = [p.detach().cpu() for p in params]
        opt.zero_grad(set_to_none=True)
        tmp.seek(0)
        begin = time.perf_counter()
        snapshot = torch.load(tmp,map_location='cpu',weights_only=True)
        for mod,state in zip(blocks,snapshot['models']):
            mod.load_state_dict(state,strict=True)
        opt.load_state_dict(snapshot['optimizer'])
        torch.set_rng_state(snapshot['cpu'])
        torch.cuda.set_rng_state(snapshot['gpu'])
        torch.cuda.synchronize()
        load_s = time.perf_counter()-begin
        replay = step(args,snapshot['next_batch'],data,modules)
    diff = [p.detach().cpu()-r for p,r in zip(params,ref)]
    relative = (sum(d.square().sum().item() for d in diff) /
                sum(r.square().sum().item() for r in ref))**.5
    result = dict(checkpoint_bytes=saved,save_s=save_s,load_s=load_s,anchors=next_batch,
                  variant=net.variant, objective=args.objective, **semantic_protocol(net.variant),
                  prior_augmentations=direct['prior_augmentations'],
                  replay_augmentations=replay['prior_augmentations'],
                  direct_loss=direct['loss'],replay_loss=replay['loss'],
                  relative_l2=relative,max_abs=max(d.abs().max().item() for d in diff),
                  step_range=sorted(set(int(v['step'].item()) for v in opt.state.values())))
    with (args.out/'resume.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    if (result['step_range'] != [(args.warmup+args.windows)//args.batch+1] or
            result['prior_augmentations'] != result['replay_augmentations'] or
            abs(direct['loss']-replay['loss'])>1e-3 or relative>1e-5):
        raise ValueError('Inspect numerical divergence after recovery')


def prepare(args):
    if getattr(args,'objective','independent') != 'independent' and args.mode != 'fixed_4d':
        raise ValueError('Only fixed_4d has a routed decision boundary')
    if any(n%args.batch for n in [args.warmup,args.windows]) or min(args.warmup,args.windows,args.batch)<1:
        raise ValueError('Warmup and measured counts must be positive multiples of batch')
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, train, _, labels, masks = bench.load_mini(args.cache, 5)
    scenes, anchors = fp.tr.fc.chronology(pack, train)
    records = images.source.build_index()
    if [r['gt_path'] for r in records]!=pack['gt_paths'] or len(anchors)!=206:
        raise ValueError('Wrong cache or train split')
    variant = 'Real_v8_pair' if args.mode.startswith('offline') else args.student
    has_offline_cache = 'segs' in pack or 'subcell_labels' in pack
    prepare_cache(pack, variant)
    permutation = np.random.default_rng(112).permutation(anchors)
    if len(permutation)<args.warmup+args.windows:
        raise ValueError('Too many requested windows')
    data = pack,records,fp.frame_times(pack),labels,masks,bench.occupied_weights(labels,masks,train).cuda()
    # Keep running statistics fixed during history and checkpoint recomputation.
    # All affine parameters and convolution weights remain trainable.
    encoder = images.source.FrozenFlashOccBackbone(args.backbone).cuda().eval()
    net = bench.RealV7BenchModel(variant,encoder.depth_w,encoder.depth_b).cuda()
    if args.mode=='pillar_4d':
        head = fp.PathHead('dual')
        head.update = ah.Update('pillar_time')
        head.cuda()
    elif args.mode=='fixed_4d':
        head = fp.PathHead('flux')
        head.occupancy = fp.PathHead('dual')
        head.cuda()
    else:
        head = None if args.mode=='offline_3d' else fp.PathHead('flux').cuda()
    params = list(encoder.parameters())+list(net.parameters())+([] if head is None else list(head.parameters()))
    opt = torch.optim.AdamW(params,lr=1e-5,weight_decay=1e-4,fused=True)
    modules = encoder,net,head,opt,params
    return data,modules,scenes,[train[k] for k in permutation],has_offline_cache,variant


def run(args):
    data,modules,scenes,order,has_offline_cache,variant = prepare(args)
    encoder,net,head,opt,params = modules
    records = data[1]
    args.out.mkdir(exist_ok=False,parents=True)
    rows = []
    before = encoder.stem[0].weight.detach().clone()
    batches = [order[j:j+args.batch] for j in range(0,args.warmup+args.windows,args.batch)]
    # Decode up to two batches ahead on CPU. No CUDA calls in the workers.
    with (ThreadPoolExecutor(args.prefetch) if args.prefetch else nullcontext()) as pool:
        pending = {}
        for j,batch in enumerate(batches):
            if j*args.batch == args.warmup:
                started = time.perf_counter()
            if pool is not None:
                for idx in range(j,min(len(batches),j+3)):
                    if idx not in pending:
                        keys = [i+off for off in ((-1,0) if head is not None else (0,))
                                for i in batches[idx]]
                        pending[idx] = {i:pool.submit(images.pixels,records[i]) for i in dict.fromkeys(keys)}
            torch.cuda.reset_peak_memory_stats()
            row = step(args,batch,data,modules,pending.pop(j,None))
            rows.append(dict(warmup=j*args.batch<args.warmup, **row))
        wall_s = time.perf_counter()-started
    if torch.equal(before,encoder.stem[0].weight) or not all(torch.isfinite(p).all() for p in params):
        raise RuntimeError('No update or nonfinite parameters')
    with (args.out/'steps.csv').open('x',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    active = [r for r in rows if not r['warmup']]
    stats = dict(mode=args.mode,variant=variant,batch=args.batch,windows=args.windows,warmup=args.warmup,
                 objective=args.objective,
                 has_offline_cache=has_offline_cache, **semantic_protocol(variant),
                 optimizer_steps_measured=len(active), gradient_accumulation=1,
                 windows_per_optimizer_step=active[0]['batch_windows'],
                 min_camera_grad_before_clip=min(r['camera_grad_before_clip'] for r in active),
                 rgb_views_per_optimizer_step=active[0]['rgb_views'],
                 semantic_h2d_bytes_per_step=active[0]['current_semantic_bytes']+active[0]['history_semantic_bytes'],
                 temporal_queries_per_step=args.batch*5*args.samples if head else 0,
                 prefetch_workers=args.prefetch,loop_windows_s=args.windows/wall_s,
                 samples_per_step=args.samples if head else 0,fold=5,recompute=args.recompute,
                 cache=str(args.cache),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
                 parameters=sum(p.numel() for p in params),scenes=sorted(set(scenes)),
                 peak_mib=max(r['allocated_mib'] for r in rows),reserved_mib=max(r['reserved_mib'] for r in rows),
                 median_data_ms=np.median([r['data_ms'] for r in active]),
                 median_train_ms=np.median([r['train_ms'] for r in active]),
                 train_windows_s=1000*args.windows/sum(r['train_ms'] for r in active),
                 total_windows_s=1000*args.windows/sum(r['total_ms'] for r in active))
    (args.out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print(json.dumps(stats),flush=True)
    if args.check_resume:
        end = args.warmup+args.windows
        ids = order[end:end+args.batch]
        if len(ids)!=args.batch:
            raise ValueError('Need a held-back training batch for recovery')
        check_resume(args,data,modules,ids)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=int,choices=(1,2,4),required=True)
    parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--objective',choices=('independent','locked','joint'),default='independent')
    parser.add_argument('--student',choices=WINDOW_STUDENTS,default='Real_v86_surface')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--backbone',type=Path,default=images.source.CKPT_PATH)
    parser.add_argument('--cache',type=Path,default=Path('work_dirs/mini_aligned.pt'))
    parser.add_argument('--recompute',action='store_true')
    parser.add_argument('--check-resume',action='store_true')
    parser.add_argument('--prefetch',type=int,choices=(0,1,2,4),default=0)
    parser.add_argument('--samples',type=int,default=2048)
    parser.add_argument('--warmup',type=int,default=8)
    parser.add_argument('--windows',type=int,default=32)
    run(parser.parse_args())
