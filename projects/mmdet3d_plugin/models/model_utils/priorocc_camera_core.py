"""Causal six-camera student, with training-only surface and optional PNG supervision."""
from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .priorocc_student_inputs import prepare_inputs, prepare_targets


class CameraStudentCore(nn.Module):
    def __init__(self, variant, backbone, samples=4096, checkpointing=True,
                 train_cfg=None, test_cfg=None, init_cfg=None):
        super().__init__()
        from tools.eval import bench_priorocc_window as w
        allowed = (('Real_v90_early','Real_v96_both') + w.bench.SCALE_STUDENTS
                   + w.bench.V9_TEACHER + w.bench.FIRST_STUDENTS + w.bench.HEIGHT_STUDENTS
                   + w.bench.PROXY_STUDENTS + w.bench.ORDER_STUDENTS + w.bench.GROUND_STUDENTS
                   + w.bench.FOREGROUND_STUDENTS + w.bench.VISUAL_STUDENTS + w.bench.BEAM_STUDENTS)
        if variant not in allowed or samples < 1:
            raise ValueError('Expected a supported RGB student and positive sample count')
        self.samples = samples
        self.checkpointing = checkpointing
        self.temporal_objective = 'independent'
        self.use_history = True
        self.encoder = w.images.source.FrozenFlashOccBackbone(backbone).eval()
        self.spatial = w.bench.RealV7BenchModel(variant, self.encoder.depth_w, self.encoder.depth_b)
        self.head = w.fp.PathHead('flux')
        self.head.occupancy = w.fp.PathHead('dual')
        self.register_buffer('weights', torch.ones(18))
        self.projector = None

    def init_weights(self):
        # Constructor imports pretrained weights. Do not reinitialize the encoder.
        pass

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()  # Freeze running statistics, retain affine gradients.
        return self

    def train_step(self, data, optimizer=None, **kwargs):
        losses = self(return_loss=True, **data)
        total = sum(losses.values())
        logs = {k: float(v.detach()) for k, v in dict(losses, loss=total).items()}
        return dict(loss=total, log_vars=logs, num_samples=len(data['token']))

    def _frame(self, frame, train):
        rgb = frame.rgb
        scales = hasattr(self.spatial,'subcell')
        with (torch.autocast('cuda', dtype=torch.bfloat16) if rgb.is_cuda else nullcontext()):
            if train and self.checkpointing and rgb.is_cuda:
                feat = checkpoint(self.encoder.encode, rgb, use_reentrant=False, return_scales=scales)
            else:
                feat = self.encoder.encode(rgb, return_scales=scales)
        return self.spatial.forward_frame(feat, None, frame.points, batch_size=len(rgb)//6,
                                          return_aux=train)

    def forward(self, return_loss=True, rescale=False, **batch):
        device = self.weights.device
        inputs = prepare_inputs(batch, device, training=return_loss)
        if not self.use_history:
            # Keep both measured ego increments. Drop past image evidence
            # before any image encoding or use by the decoder.
            inputs = inputs._replace(previous=None,history_rows=())
        if return_loss and (self.projector is None or not self.training):
            raise RuntimeError('Call set_training_data and train before computing losses')
        previous = None
        self.spatial.eval()
        try:
            with torch.no_grad():
                if inputs.previous is not None:
                    previous = self._frame(inputs.previous, False)[0]
                    if previous.is_cuda:
                        previous = previous.half()
                if not return_loss:
                    return self._predict(inputs, self._frame(inputs.current, False)[0], previous)
        finally:
            self.spatial.train(self.training)
        target = prepare_targets(batch, self.projector, device)
        current, dp, aux, _ = self._frame(inputs.current, True)
        return self._losses(inputs, target, current, dp, aux, previous)

    def _losses(self, inputs, t, y, dp, aux, previous):
        from tools.eval import bench_priorocc_window as w
        b, fp, net = w.bench, w.fp, self.spatial
        if ((t.foreground_target is not None) != (net.variant in b.FOREGROUND_STUDENTS) or
                (t.subcell_target is not None) != (net.variant in b.SCALE_TEACHER) or
                (t.seg_target is not None) != (net.variant in b.V9_TEACHER)):
            raise ValueError('Unexpected or missing camera supervision')
        gt, mask, pts = t.gt[:, 0], t.mask[:, 0], inputs.current.points
        q, pairs, hits = b.surface.surface_targets(pts, gt, mask, b.GRID_CFG, return_hits=True)
        logits, classes = y[mask].float(), gt[mask].long()
        mode = net.variant.rsplit('_',1)[1]
        joint_q, joint_gt, joint_mask = q, gt, mask
        if net.variant in b.PROXY_STUDENTS[1:]:
            q,pairs,joint_q,joint_gt,joint_mask = b.physical_surface.supervision(
                mode,pts,gt,mask,b.GRID_CFG,q,pairs)
        if net.variant in b.FIRST_STUDENTS:
            joint = b.first_surface_joint.loss(dp, aux['joint'], hits, self.weights, mode)
        else:
            joint = b.joint_support_loss(dp, pts, aux['joint'], None, joint_q,
                                         joint_gt,joint_mask,self.weights)
        sv = aux['s_vis_log']
        losses = dict(
            loss_occ=F.cross_entropy(logits, classes, weight=self.weights) +
                     b.conditional_log_iou(logits, classes),
            loss_depth=.2*joint + .5*b._depth_loss(dp, t.lidar_depth),
            loss_pair=.2*b.surface.pair_loss(aux['joint'], pairs, b.D_BINS, b.FH*b.FW),
            loss_pvg=net.net.compute_pvg_loss(aux['p_vg_log'], gt, mask, weight=.25),
            loss_visible=net.lifter.vis_2d_ce_loss(sv, q, weight=.25),
            loss_ray=b.pv6.ray_project_3d_to_2d_geo_corr_loss(sv, y, dp, pts, b.GRID_CFG, weight=.15))
        if net.variant in b.ORDER_STUDENTS:
            losses['loss_foreground'] = .25*b.foreground_order.loss(sv,q,mode)
        if net.variant in b.FOREGROUND_STUDENTS:
            losses['loss_foreground'] = .25*b.foreground_transfer.from_counts(
                sv,t.foreground_target,q,'both' if net.variant in b.COLUMN_STUDENTS else mode)
        if net.variant in b.SCALE_STUDENTS:
            semantic, ownership = b.subcell.supervision(*aux['subcell'], hits, t.subcell_target)
            losses['loss_subcell'] = .25*semantic + .2*ownership
        if net.variant in b.V9_TEACHER:
            losses['loss_teacher'] = .25*b.pv7.teacher_loss(sv, q, t.seg_target, mode)
        if y.is_cuda:
            from tools.eval.transport_kernel import index_maps
            maps = inputs.training_maps(fp.ego_motion.predict, index_maps, y.device)
        else:
            deltas = [fp.ego_motion.extrapolate(p, g, 'acceleration')
                      for p, g in zip(inputs.prev2cur, inputs.gaps)]
            maps = torch.stack([torch.stack([fp.indices(d, k, 200, 200, y.device).T
                                             for k in range(5)]) for d in deltas]).long()
        losses['loss_temporal'] = self._temporal_loss(y, previous, maps, t)
        return losses

    def _temporal_loss(self, y, previous, maps, t):
        """Keep sampling and its matching estimator out of the inference path."""
        from tools.eval import bench_priorocc_window as w
        selected = []
        for visible in (t.mask & (t.gt < 18)).flatten(2).flatten(0, 1):
            valid = visible.nonzero().flatten()
            if len(valid) < self.samples:
                raise ValueError('Insufficient visible sites for temporal sampling')
            selected.append(valid[torch.randperm(len(valid), device=y.device)[:self.samples]])
        ids = torch.stack(selected).view(len(y), 5, self.samples)
        votes = self._training_votes(y,previous,maps,ids,t)
        labels = t.gt.flatten(2).gather(2, ids).long()
        return w.temporal_loss(self.head, votes, labels,objective=self.temporal_objective)

    def _training_votes(self, current, previous, maps, ids, targets):
        """Separate temporal sampling from any training-only gradient rules."""
        from tools.eval import bench_priorocc_window as w
        if self.use_history:
            return w.selected_votes(current,previous,maps,ids)
        votes = w.selected_votes(current,current.detach(),maps,ids)
        return votes*votes.new_tensor([1,0,1,0]).view(1,1,4,1)

    def _predict(self, inputs, now, old):
        from tools.eval import forecast_paths as fp
        def probabilities(x):
            if x is not None:
                p = x.float().softmax(-1)
                return (p.half() if p.is_cuda else p).contiguous()
        if now.is_cuda:
            from tools.eval.path_kernel import prepare, predict
            config = prepare(self.head)
        rows = []
        stream = inputs.observations(probabilities(now), probabilities(old), fp.ego_motion.extrapolate)
        for token, (pair, motion, first) in zip(inputs.tokens, stream):
            if now.is_cuda:
                out = predict(pair, motion, config, first=first)
            else:
                if first:
                    pair = (torch.zeros_like(pair[1]), pair[1])
                steps = []
                for k in range(5):
                    table = fp.indices(motion, k, 200, 200, 'cpu')
                    labels = [self.head.decide(fp.query(pair, table, ids), k).byte()
                              for ids in torch.arange(640000).split(32768)]
                    steps.append(torch.cat(labels).view(200, 200, 16))
                out = torch.stack(steps)
            arr = out.cpu().numpy()
            rows.append(dict(sample_token=token, occ_current=arr[0], occ_future=arr[1:]))
        return rows
