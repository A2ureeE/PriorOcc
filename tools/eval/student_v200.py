"""A nonuniform 2-D prior: the same angular support in RGB, depth, lift and labels."""
import torch
import torch.nn.functional as F
from tools.eval import frames_v200 as frames, protocol_v150 as views

rays,ar = frames.rays,frames.ar
b,fp = ar.b,ar.fp


def register(frame,k,s2e,grid):
    K = k.flatten(0,1).cpu()
    poses = s2e.flatten(0,1).cpu()
    edges = torch.from_numpy(rays.cuts(K.numpy(),poses.numpy(),grid))
    geometry = rays.rays(K,poses,edges,frame.rgb.device)
    return frame._replace(points=geometry[0]),geometry


def angular_inputs(batch,grid,device,training):
    """Keep the causal field checks of the common adapter and replace only geometry."""
    obs = ar.adapter.prepare_inputs(batch,device,training=training)
    now,geo = register(obs.current,batch['K'][:,1],batch['s2e'][:,1],grid)
    prev = None
    if obs.previous is not None:
        ids = list(obs.history_rows)
        prev,_ = register(obs.previous,batch['K'][ids,0],batch['s2e'][ids,0],grid)
    return obs._replace(current=now,previous=prev),geo


def matched_loss(net,inputs,geom,t,y,dp,aux,previous):
    """The v150 loss for Real_v96_both, with exact quadrants instead of constant dy."""
    if (net.spatial.variant!=views.train.BASE_MODEL or t.foreground_target is not None
            or t.subcell_target is not None or t.seg_target is not None
            or inputs.current.points is not geom[0]):
        raise ValueError('Wrong supervision or ray mapping')
    gt,mask,pts = t.gt[:,0],t.mask[:,0],geom[0]
    q,pairs,_ = rays.targets(geom,gt,mask,b.GRID_CFG)
    logits,classes = y[mask].float(),gt[mask].long()
    joint = b.joint_support_loss(dp,pts,aux['joint'],None,q,gt,mask,net.weights)
    sv = aux['s_vis_log']
    losses = dict(
        loss_occ=F.cross_entropy(logits,classes,weight=net.weights)+b.conditional_log_iou(logits,classes),
        loss_depth=.2*joint+.5*b._depth_loss(dp,t.lidar_depth),
        loss_pair=.2*b.surface.pair_loss(aux['joint'],pairs,b.D_BINS,b.FH*b.FW),
        loss_pvg=net.spatial.net.compute_pvg_loss(aux['p_vg_log'],gt,mask,weight=.25),
        loss_visible=net.spatial.lifter.vis_2d_ce_loss(sv,q,weight=.25),
        loss_ray=b.pv6.ray_project_3d_to_2d_geo_corr_loss(sv,y,dp,pts,b.GRID_CFG,weight=.15))
    if y.is_cuda:
        from tools.eval.transport_kernel import index_maps
        maps = inputs.training_maps(fp.ego_motion.predict,index_maps,y.device)
    else:
        deltas = [fp.ego_motion.extrapolate(p,g,'acceleration') for p,g in zip(inputs.prev2cur,inputs.gaps)]
        maps = torch.stack([torch.stack([fp.indices(d,k,200,200,y.device).T
                                         for k in range(5)]) for d in deltas]).long()
    losses['loss_temporal'] = net._temporal_loss(y,previous,maps,t)
    return losses


class Student(views.Student):
    def configure(self,arm,seed):
        grid,sep,mode = arm.partition('_')
        if (grid not in frames.GRIDS or sep!='_' or mode not in ('bgr','rgb')
                or self.spatial.variant!=views.train.BASE_MODEL or not self.use_history
                or self.temporal_objective!='independent' or self.spatial.requires_prior
                or self.projector is not None and (not isinstance(self.projector,frames.Windows)
                                                    or self.projector.policy!=arm)):
            raise ValueError('Unregistered nonuniform student')
        super().configure('reflect',seed)
        self.grid,self.arm = grid,arm

    def forward(self,return_loss=True,rescale=False,**batch):
        if return_loss and (self.projector is None or not self.training):
            raise ValueError('Training requires registered LiDAR supervision')
        if not return_loss and (self.training or self.projector is not None):
            raise ValueError('Use reloaded models and pure RGB for validation')
        x,geometry = angular_inputs(batch,self.grid,self.weights.device,return_loss)
        previous = None
        self.spatial.eval()
        try:
            with torch.no_grad():
                if x.previous is not None:
                    previous = self._frame(x.previous,False)[0]
                    if previous.is_cuda:
                        previous = previous.half()
                if not return_loss:
                    return self._predict(x,self._frame(x.current,False)[0],previous)
        finally:
            self.spatial.train(self.training)
        t = ar.adapter.prepare_targets(batch,self.projector,self.weights.device)
        y,dp,aux,_ = self._frame(x.current,True)
        return matched_loss(self,x,geometry,t,y,dp,aux,previous)

    def train_step(self,data,optimizer=None,**kwargs):
        record = super().train_step(data,optimizer,**kwargs)
        record['log_vars']['raster_'+self.arm] = 1.
        return record
