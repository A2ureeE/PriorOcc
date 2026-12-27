"""Six-view RGB prior that reads detail outside the initial geometry projection."""
from contextlib import nullcontext
import torch
from torch.utils.checkpoint import checkpoint
from tools.eval import context_v194 as camera, protocol_v150 as views

ARMS = dict.fromkeys(camera.RULES,6)
PROTOCOL = 'same_view_semantics_by_depth'
b = views.train.b
SOURCES = (camera,views,*views.SOURCES,b.pv7,b.pv6,b.surface)


class Student(views.Student):
    def _install(self,extended):
        if not hasattr(self.head,'camera'):
            self.head.camera = camera.CameraPrior(extended).to(self.weights.device)
        if len(self.head.camera.weight)!=(34 if extended else 17):
            raise ValueError('Expected matched classifier width')

    def load_state_dict(self,state_dict,strict=True,assign=False):
        if not strict or 'head.camera.weight' not in state_dict:
            raise ValueError('Expected a complete prior')
        self._install(len(state_dict['head.camera.weight'])==34)
        return super().load_state_dict(state_dict,strict=True,assign=assign)

    def configure(self,arm,seed):
        model = self.spatial
        if (arm not in ARMS or not self.use_history or model.variant!=views.train.BASE_MODEL
                or not model.net.factorized or not model.student or model.requires_prior
                or model.lifter.rank!=2 or hasattr(model,'live_transform')
                or b.GRID_CFG!=dict(x=(-40.,40.,.4),y=(-40.,40.,.4),z=(-1.,5.4,.4))):
            raise ValueError('Expected a matched factorized RGB student')
        self._install(camera.RULES[arm][0])
        super().configure('reflect',seed)
        self.arm = arm

    def _frame(self,frame,train):
        mask = getattr(self,'active_mask',None)
        rgb = frame.rgb if mask is None else views.reflect(frame.rgb,mask)
        with (torch.autocast('cuda',dtype=torch.bfloat16) if rgb.is_cuda else nullcontext()):
            if train and self.checkpointing and rgb.is_cuda:
                feat = checkpoint(self.encoder.encode,rgb,use_reentrant=False,return_scales=False)
            else:
                feat = self.encoder.encode(rgb,return_scales=False)
        if mask is not None:
            feat = views.reflect(feat,mask)
        sp = self.spatial
        raw = sp.depth_conv(feat.float())
        context = raw[:,88:]
        before = sp.lifter.forward_marginal(raw[:,:88],context,None)
        dp,sv,alpha,u,v = self.head.camera(feat,before,self.arm,sp.lifter.j_scale)
        pack = (sv,alpha,u,v,sp.lifter)
        bev,summary = b.pv7.lift_compact_v7(frame.points,dp,context,None,sp.vbasis,b.GRID_CFG,
                          lifter_pack=pack,use_prior=True,batch_size=len(rgb)//6,height_mode=sp.height_mode)
        if train:
            y,aux = sp.net(bev,summary,return_aux=True)
            aux.update(s_vis_log=sv,joint=pack)
        else:
            y,aux = sp.net(bev,summary),None
        return y,dp,aux,None

    def train_step(self,data,optimizer=None,**kwargs):
        result = super().train_step(data,optimizer,**kwargs)
        result['log_vars']['camera_'+self.arm] = 1.
        return result


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training') or ()
    if (arm not in ARMS or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or (meta.get('details') or {}).get('experiment')!='v194'
            or meta['details'].get('protocol')!=PROTOCOL
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta.get('model')!=views.train.BASE_MODEL
            or not hasattr(model.head,'camera')
            or any(r.get('epoch')!=i or r.get('camera_'+arm)!=1.
                   or sum(k.startswith('camera_') for k in r)!=1
                   for i,r in enumerate(rows,1))):
        raise ValueError('Unmatched image-prior experiment')
    model.configure(arm,meta['seed'])
