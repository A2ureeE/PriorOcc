"""Causal RGB deployment with foreground evidence and a shared spatial model."""
import json
from pathlib import Path
import torch

from tools.eval import stream_v230 as st, fast_v250 as fast, compare_v242 as base, compare_v245 as adapter

c,t,q,o,f = base.c,base.t,base.q,base.o,base.f
require,digest = c.require,c.digest
REGISTRY = dict(native='v223/native',all_restore='v229/all_restore',inverse8='v236/inverse8',
                pixel='v242/pixel',other='v244/pixel_other',semantic='v247/pixel-only_prior-2',
                surface='v247/other-only_prior-2',independent='v248/independent')
RAY = ('semantic','surface','independent')
POSITION = ('pixel','other',*RAY)
SCHEDULE = Path('experiment_reports/v242/schedule.json')


def report(arm):
    folder = Path('experiment_reports')/REGISTRY[arm]
    meta = json.loads((folder/'results.json').read_text())
    require(not meta['smoke'] and digest(folder/'counts.npz')==meta['counts']
            and meta['camera']==digest(t.cache.REPORT),'Missing full trial')
    return folder,meta


def schedule(device):
    info = json.loads(SCHEDULE.read_text())
    require(info['anchors']==206,'Missing training positions')
    n,a = base.blend.from_moments(torch.tensor(info['mean'],device=device),'pixel')
    require(n.min()>=1 and n.max()<=4 and torch.isfinite(a).all() and a.min()>=0 and a.max()<=1,
            'Wrong integral schedule')
    return n.int().contiguous(),a.contiguous()


def reference(xyz,raw,visual,schedule,ground):
    sites = c.quick.sites(xyz,raw,'other' if ground is not None else 'top2',ground)
    active = q.effective(xyz,sites)
    native = t.space.locations(xyz)
    p = o.flatten(raw*active)
    n,a = schedule
    mass = base.blend.mix(p,n.long(),a)
    grid = torch.where(active,o.images(mass,raw.shape),raw)
    ratio = raw.flatten()[native.depth].sum()/raw.flatten()[sites.depth].sum().clamp_min(1.e-20)
    use = grid.flatten()[sites.depth]>0
    keep = t.space.Sites(sites.depth[use],sites.ray[use],sites.column[use],1,sites.rays)
    selected = torch.zeros_like(raw.flatten()).scatter_(0,sites.depth,grid.flatten()[sites.depth])
    return t.space.pool(keep,grid,visual)*ratio,o.flatten(selected.view_as(raw))


class Stream:
    def __init__(self,model,arm,precision='fast',device='cuda'):
        require(precision in ('fast','torch') and arm in REGISTRY,'Invalid deployment')
        require(precision=='fast' or arm in POSITION,'No dense baseline requested')
        self.model,self.arm,self.device = model,arm,device
        folder,meta = report(arm)
        require(meta['provenance']['source']==model.signature['checkpoint'],'Checkpoint mismatch')
        self.metadata = digest(folder/'results.json')
        self.fast = precision=='fast'
        self.heads = st.heads(meta,device)
        self.sched = schedule(device) if arm in POSITION else None
        self.weight = c.train_weight().to(device) if arm in ('surface','other') else None
        self.prior = f.load(0).to(device).requires_grad_(False) if arm in (*RAY,'inverse8') else None
        self.modules,self.bonuses = {},{}
        if arm in RAY:
            require(meta['provenance']['factor']==2,'Unsupported cell size')
            for s in t.SEEDS:
                config = meta['training'][str(s)]['config']
                require(config['mode']=='only_prior','Incorrect calibration')
                module = adapter.restore(config,device)[1]
                self.modules[s] = module
                self.bonuses[s] = (2.*torch.tanh(module.weight.detach()[4:]/2.)).contiguous()
        self.reset()

    def reset(self):
        self.previous,self.seed = None,None

    def lift(self,x,k,e,seed,debug=False):
        if self.arm not in POSITION:
            return fast.old.project(self.model,self.prior,x,k,e,self.arm),None,None
        xyz = t.space.frustum(k,e)
        depth,visual = t.space.distributions(self.model,x)
        p = o.flatten(depth).contiguous()
        ground = c.quick.prior.predict(x,self.weight).contiguous() if self.weight is not None else None
        cue = None
        if self.arm in RAY:
            d = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
            z,a = self.prior.rows(o.flatten(x),d)
            score = None if self.arm=='independent' else a.sigmoid()
            if self.fast:
                cue = fast.semantic(xyz,p,z,score,self.bonuses[seed])
            else:
                loc,valid = f.labels.cell_indices(xyz)
                cue = fast.tr.reduce(p,o.flatten(valid),o.flatten(loc),z,
                      torch.zeros_like(p) if score is None else score,
                      'independent' if score is None else 'paired',2).half()
        if self.fast:
            bev,values = fast.visual(xyz,p,visual,self.sched,ground,debug)
        else:
            bev,values = reference(xyz,depth,visual,self.sched,ground)
        return bev,cue,values

    def adjust(self,raw,cue,seed):
        if cue is None:
            return raw.float().softmax(-1).half().contiguous()
        if self.fast:
            return fast.adjust(raw,cue)
        return self.modules[seed].volume(raw.float(),cue,2)

    @torch.inference_mode()
    def step(self,rgb,calibration,seed=0):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'Single six-camera capture required')
        pose,cold = st.geometry(calibration)
        if cold:
            self.reset()
        elif self.previous is None or seed!=self.seed:
            raise ValueError('No compatible history')
        k,e = (a.to(self.device,non_blocking=True) for a in calibration[:2])
        with torch.autocast('cuda',dtype=torch.float16):
            x = t.cache.features(self.model,rgb.to(self.device,non_blocking=True))
        bev,cue,_ = self.lift(x.float(),k,e,seed)
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.model.spatial(bev.contiguous(memory_format=torch.channels_last))[0]
        now = self.adjust(raw,cue,seed)
        pair = (now if cold else self.previous,now)
        label = t.kernel.predict(pair,pose,self.heads[seed],first=cold)
        self.previous,self.seed = now,seed
        return label,pair,pose,cold
