"""Use visible surface outcomes as class-and-range scores, only during training."""
from tools.eval import projection_score_v177 as score, protocol_v150 as views

ARMS = dict.fromkeys(score.MODES,6)
PROTOCOL = 'visible_joint_depth_cuts'
SOURCES = (score,views,*views.SOURCES,views.train.b.surface,views.train.b.pv7)


class Student(views.Student):
    def configure(self,arm,seed):
        if arm not in ARMS or self.spatial.variant!=views.train.BASE_MODEL:
            raise ValueError('Expected a camera prior from the matched training cohort')
        super().configure('reflect',seed)
        self.score_mode = arm

    def _losses(self,inputs,t,y,dp,aux,previous):
        losses = super()._losses(inputs,t,y,dp,aux,previous)
        b = views.train.b
        hits = b.surface.quadrant_hits(inputs.current.points,t.gt[:,0],t.mask[:,0],b.GRID_CFG)
        geometry,semantic = score.objective(dp,aux['joint'],hits,self.score_mode)
        # Replace only the explicit anti-swap term. All other losses stay live.
        losses.pop('loss_pair')
        losses['loss_cut_geometry'] = .2*geometry
        losses['loss_'+self.score_mode] = .2*semantic
        return losses


def restore(model,meta):
    arm = meta.get('mode')
    rows = meta.get('training') or ()
    if (arm not in ARMS or len(rows)!=ARMS[arm] or meta.get('epochs')!=len(rows)
            or (meta.get('details') or {}).get('experiment')!='v177'
            or meta.get('teacher') is not None or not meta.get('use_history')
            or meta.get('temporal_objective')!='independent'
            or model.projector is not None or meta.get('model')!=views.train.BASE_MODEL
            or any(row.get('epoch')!=i or 'loss_pair' in row
                or 'loss_cut_geometry' not in row or 'loss_'+arm not in row
                or sum('loss_'+m in row for m in ARMS)!=1 for i,row in enumerate(rows,1))):
        raise ValueError('Unmatched projection scores')
