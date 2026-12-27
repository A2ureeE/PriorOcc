"""One 6-camera model, loaded without any experiment labels, teacher or precomputed trajectory."""
from pathlib import Path
import torch
from torch.nn import functional as F
from tools.eval import stream_v293 as engine, fast_v308 as fast, package_v308 as weights, halo_v305 as halo

base,t,route,reference = engine.base,engine.t,engine.route,engine.reference
require = weights.require


class Stream:
    def __init__(self,model,seed=0,device='cuda',root=weights.ROOT,inspect=False):
        self.device,self.model,self.root = device,model,Path(root)
        self.inspect = inspect
        self.history = engine.fast.History()
        self.host = torch.empty((2,200,200,25),dtype=torch.float16,pin_memory=True)
        self.ready = torch.cuda.Event()
        self.checks = []
        engine.fast.build()
        halo.build()
        self.configure(seed)

    def configure(self,seed):
        modules,beta,self.motion = weights.load(seed,self.model.signature['checkpoint'],self.root,self.device)
        self.seed = seed
        self.metadata = weights.digest(self.root/('model'+str(seed)+'.npz'))
        self.student = modules['student']
        self.beta = beta.tanh().contiguous()
        self.mod = modules['observation']
        self.bonus = (2.*torch.tanh(self.mod.weight.detach()[4:]/2.)).contiguous()
        self.clock = t.kernel.prepare(modules['clock'])
        self.reset()

    def reset(self):
        self.history.clear()
        self.previous = None
        self.slot = 0

    def grid(self,feature,layer,k,e,debug=False,keep=False):
        xyz = t.space.frustum(k,e)
        depth,visual = t.space.distributions(self.model,feature)
        p = fast.o.flatten(depth).contiguous()
        direction = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
        image = F.layer_norm(fast.o.flatten(layer),(256,))
        code = self.student.net(torch.cat([image,4.*direction],1)).contiguous()
        return fast.lift(xyz,p,visual,code,self.beta,self.bonus,keep,debug)

    def measure(self,rgb,inputs,seed,keep=False):
        require(rgb.device.type=='cpu' and rgb.dtype==torch.uint8 and rgb.shape==(6,256,704,3),
                'Provide the six cropped RGB images in temporal order')
        require(seed==self.seed,'Configure the required model before beginning a scene')
        k,e = (v.to(self.device,non_blocking=True) for v in inputs[:2])
        pose,cold = reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None:
            raise ValueError('History must begin at the first frame of a scene')
        with torch.autocast('cuda',dtype=torch.float16):
            frame = rgb.to(self.device,non_blocking=True)
            feature,layer = base.taps.features(self.model,frame,('pyramid',))
        grid,shift,cue = self.grid(feature.float(),layer['pyramid'].float(),k,e,keep=keep)
        with torch.autocast('cuda',dtype=torch.float16):
            logits = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        uncorrected = logits.float().softmax(-1).half().contiguous()
        packet = reference.columns.compact(uncorrected)
        self.host[self.slot].copy_(packet,non_blocking=True)
        self.ready.record()
        return logits,shift,cue,pose,cold

    def trajectories(self,inputs,pose):
        raw,gaps = inputs[2:]
        maps = route.trajectory(pose,200,200,self.device) if gaps[0]>0. else None
        self.ready.synchronize()
        now = self.host[self.slot].numpy()
        last = self.host[1-self.slot].numpy()
        tracks = self.history.step(now,raw,gaps)
        self.slot = 1-self.slot
        require((tracks is None)==(maps is None),'Unexpected movement before three frames')
        links = halo.select(tracks,now,last,float(gaps[1]),self.motion,self.inspect)
        return links,maps

    @torch.inference_mode()
    def step(self,rgb,inputs,seed=None):
        logits,shift,_,pose,cold = self.measure(rgb,inputs,self.seed if seed is None else seed)
        now = fast.ev.adjust(logits,shift)
        prev = now if cold else self.previous
        links,maps = self.trajectories(inputs,pose)
        if links is None:
            labels = t.kernel.predict((prev,now),pose,self.clock,first=cold)
        else:
            first = engine.sparse.transfer(now,links[0])
            second = engine.sparse.transfer(prev,links[1],True)
            labels = route.predict(prev,now,maps,self.clock,first,second)
            if self.inspect:
                self.checks.append([engine.check_plan(now,links[0],first,False),
                                    engine.check_plan(prev,links[1],second,True)])
        self.previous = now
        return labels
