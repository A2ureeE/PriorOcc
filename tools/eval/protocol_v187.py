"""Ask the same 2D prior to resolve surfaces proposed by its 3D decoder."""
from contextlib import nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from tools.eval import ray_queries_v187 as query, protocol_v150 as views

RULES = dict(claim='matched',claim_product='product',claim_shared='shared',reread='repeat')
ARMS = dict.fromkeys(RULES,6)
PROTOCOL = 'sparse_surface_competition'
SOURCES = (query,views,*views.SOURCES,views.train.b.pv7,views.train.b.pv6)


class Student(views.Student):
    def _install(self):
        if not hasattr(self.head,'surface'):
            self.head.surface = query.SurfaceReadout().to(self.weights.device)

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if not strict or 'head.surface.weight' not in state_dict:
            raise ValueError('Expected the complete surface readout')
        self._install()
        return super().load_state_dict(state_dict,strict=True,assign=assign)

    def configure(self,arm,seed):
        model = self.spatial
        if (arm not in ARMS or not self.use_history or model.variant!=views.train.BASE_MODEL
                or not model.net.factorized or not model.student or model.requires_prior
                or model.lifter.rank!=2 or hasattr(model,'live_transform')
                or views.train.b.GRID_CFG!=dict(x=(-40.,40.,.4),y=(-40.,40.,.4),z=(-1.,5.4,.4))):
            raise ValueError('Expected a matched factorized RGB student')
        self._install()
        super().configure('reflect',seed)
        self.arm = arm

    def _frame(self,frame,train):
        # Specialize the existing Real_v96_both path to keep the compact factors
        # available at inference. There is no second encoder or spatial pass.
        mask = getattr(self,'active_mask',None)
        rgb = frame.rgb if mask is None else views.reflect(frame.rgb,mask)
        with (torch.autocast('cuda',dtype=torch.bfloat16) if rgb.is_cuda else nullcontext()):
            if train and self.checkpointing and rgb.is_cuda:
                feat = checkpoint(self.encoder.encode,rgb,use_reentrant=False,return_scales=False)
            else:
                feat = self.encoder.encode(rgb,return_scales=False)
        if mask is not None:
            feat = views.reflect(feat,mask)
        b,sp = views.train.b,self.spatial
        raw = sp.depth_conv(feat.float())
        context = raw[:,88:]
        dp,sv,alpha,u,v = sp.lifter.forward_marginal(raw[:,:88],context,None)
        pack = (sv,alpha,u,v,sp.lifter)
        bev,summary = b.pv7.lift_compact_v7(frame.points,dp,context,None,sp.vbasis,b.GRID_CFG,
                          lifter_pack=pack,use_prior=True,batch_size=len(rgb)//6,height_mode=sp.height_mode)
        if train:
            y,aux = sp.net(bev,summary,return_aux=True)
            aux.update(s_vis_log=sv,joint=pack)
        else:
            y,aux = sp.net(bev,summary),None
        y = self.head.surface(y,frame.points,dp,pack,RULES[self.arm])
        return y,dp,aux,None

    def train_step(self,data,optimizer=None,**kwargs):
        result = super().train_step(data,optimizer,**kwargs)
        result['log_vars']['surface_'+self.arm] = 1.
        return result


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training') or ()
    if (arm not in ARMS or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or (meta.get('details') or {}).get('experiment')!='v187'
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta.get('model')!=views.train.BASE_MODEL
            or not hasattr(model.head,'surface')
            or any(r.get('epoch')!=i or r.get('surface_'+arm)!=1.
                   or sum(k.startswith('surface_') for k in r)!=1
                   for i,r in enumerate(rows,1))):
        raise ValueError('Unmatched surface experiment')
    model.configure(arm,meta['seed'])
