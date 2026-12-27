"""Six RGB images to one current or five current/future label volumes.

The single-frame baseline uses the public camera clock. Every extended
model runs exactly one image encoder and one shared BEV decoder per call.
No input-dependent state other than the preceding probability grid survives.
"""
from pathlib import Path
import json
import torch

from tools.eval import stream_v230 as st, taps_v261 as taps, fast_v278 as fast, dev_v270 as dev

x,t = dev.x,dev.x.t
digest,require = x.digest,x.require
o,ev = x.o,fast.evidence
REGISTRY = {'single':'v277/m1public','temporal':'v277/m1public','clock':'v277/m1clock',
            'geometry':'v277/m1geometry','range':'v277/m1range','prior':'v270/blind-original-center'}


def report(arm):
    root = Path('experiment_reports')/REGISTRY[arm]
    info = json.loads((root/'results.json').read_text())
    require(info['counts']==digest(root/'counts.npz') and not info['smoke'],'Invalid fit')
    source = info.get('provenance',info)['source']
    return root,info,source


def observations(table,j,arm):
    key = 'public' if arm in ('single','temporal') else 'lidar'
    k,e = (torch.as_tensor(table[a][j:j+1]) for a in ('K',key))
    return k,e,table['prev2cur'][j],table['gaps'][j]


class Stream:
    def __init__(self,model,arm,device='cuda'):
        folder,info,source = report(arm)
        require(model.signature['checkpoint']==source,'Unmatched spatial model')
        self.metadata = digest(folder/'results.json')
        self.model,self.arm,self.device = model,arm,device
        self.reset()
        if arm=='single':
            return
        if arm=='prior':
            self.prior = dev.classifier.load('center',device=device)
            self.modules,self.bonuses = {},{}
            for s in t.SEEDS:
                config = info['training'][str(s)]['config']
                require(config['mode']=='only_prior','Wrong fitted prior')
                m = x.v.restore(config,device)[1]
                self.modules[s] = m
                self.bonuses[s] = (2.*torch.tanh(m.weight.detach()[4:]/2.)).contiguous()
        else:
            info = dict(training={k:r['temporal'] for k,r in info['training'].items()})
        self.heads = st.heads(info,device)

    def reset(self):
        self.previous,self.seed = None,None

    def grid(self,base,layer,k,e,seed,debug=False,keep=False):
        if self.arm not in ('range','prior'):
            mode = 'all_restore' if self.arm=='geometry' else 'native'
            return ev.old.project(self.model,None,base,k,e,mode),None
        xyz = t.space.frustum(k,e)
        depth,visual = t.space.distributions(self.model,base)
        p = o.flatten(depth).contiguous()
        cue = classes = None
        if self.arm=='prior':
            direction = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
            z,a = self.prior.rows(o.flatten(layer),direction)
            cue = ev.semantic(xyz,p,z,a.sigmoid(),self.bonuses[seed])
            if keep:
                classes = z.softmax(1)
        return fast.lift(xyz,p,visual,classes,debug),cue

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=0):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'Expect exactly six in-memory camera images')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        if self.arm!='single':
            pose,cold = st.geometry(inputs)
            if cold:
                self.reset()
            elif self.previous is None or seed!=self.seed:
                raise ValueError('Missing history or weights changed without a reset')
        with torch.autocast('cuda',dtype=torch.float16):
            frame = rgb.to(self.device,non_blocking=True)
            if self.arm=='prior':
                base,layer = taps.features(self.model,frame,('pyramid',))
            else:
                base = t.cache.features(self.model,frame)
        grid,cue = self.grid(base.float(),layer['pyramid'].float() if self.arm=='prior' else None,k,e,seed)
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        if self.arm=='single':
            return raw.argmax(-1).byte()[None]
        now = (ev.adjust(raw,cue) if cue is not None else raw.float().softmax(-1).half().contiguous())
        pair = (now if cold else self.previous,now)
        label = t.kernel.predict(pair,pose,self.heads[seed],first=cold)
        self.previous,self.seed = now,seed
        return label
