"""Standalone inference from a single exported state, without training archives."""
from pathlib import Path

import torch
from torch.nn import functional as F

from . import inference, model, stream

FORMAT = 'priorocc34-stream-1'
FAMILIES = ('prior','native','m1')


def skeleton(family):
    if family not in FAMILIES:
        raise ValueError('Unknown projection')
    net = model.Network(replay=False)
    if family=='m1':
        del net.body.projection,net.observation,net.motion
    elif family=='native':
        del net.body.projection.channel
    return net.eval().requires_grad_(False)


def restore(family,state):
    net = skeleton(family)
    expected = net.state_dict()
    if state.keys()!=expected.keys():
        raise ValueError('Unexpected parameter names')
    for name,value in state.items():
        ref = expected[name]
        if (not isinstance(value,torch.Tensor) or ref.shape!=value.shape or ref.dtype!=value.dtype
                or not value.isfinite().all()):
            raise ValueError('Invalid tensor '+name)
    net.load_state_dict(state,strict=True)
    return net


def read(path,sha256):
    path = Path(path)
    if model.digest(path)!=sha256:
        raise ValueError('Changed exported state')
    item = torch.load(path,map_location='cpu',weights_only=True)
    if item['format']!=FORMAT or set(item)!={'format','family','state','source'}:
        raise ValueError('Unexpected model version')
    return restore(item['family'],item['state']),item['family'],item['source']


def optimize(net,mode):
    if mode not in ('base','fold','graph'):
        raise ValueError('Unknown inference option')
    net.to('cuda',memory_format=torch.channels_last).eval().requires_grad_(False)
    if mode!='base' and inference.fold(net.body)!=68:
        raise ValueError('Unexpected normalization count')
    stream.packed.preconvert(net.body)
    return inference.capture(net.body) if mode=='graph' else ()


class Runtime(stream.Stream):
    """One scene stream. Pass chronological sequence.Frame values to predict()."""
    def __init__(self,net,family,mode):
        if family not in ('prior','native'):
            raise ValueError('Expected an image student')
        self.family = family
        self.net = net
        self.graphs = optimize(net,mode)
        stream.packed.Stream.__init__(self,source='.',prepared=True)

    def configure(self,seed):
        if seed!=0:
            raise ValueError('One set of weights per stream')
        self.seed = seed
        self.motion = self.net.motion.cpu().numpy().copy()
        self.model = self.net.body
        self.student = self.model.projection
        if self.family=='prior':
            self.beta = self.student.channel.tanh().contiguous()
        self.bonus = F.pad(2.*(self.net.observation.weight/2.).tanh(),(0,1)).contiguous()
        self.clock = self.net.clock.tables()
        self.reset()

    def grid(self,feature,layer,k,e,debug=False,keep=False):
        if self.family=='prior':
            return super().grid(feature,layer,k,e,debug,keep)
        from . import native
        grid,xyz,p = native.lift(self.model,feature,k,e)
        code = native.image_code(self.student,layer,xyz)
        shift,cue = native.write(xyz,p,code,self.bonus,keep)
        return grid,shift,cue


class Matched:
    """Native M1 plus its independently fitted readout with one previous frame."""
    def __init__(self,net,mode):
        self.graphs = optimize(net,mode)
        self.model = net.body
        self.clock = net.clock.tables()
        self.reset()

    def reset(self):
        self.last = None

    @torch.inference_mode()
    def predict(self,frame):
        from . import camera, native
        if frame.rgb.shape!=(6,256,704,3) or frame.rgb.dtype!=torch.uint8 or frame.rgb.device.type!='cpu':
            raise ValueError('Expected six cropped CPU RGB images')
        inputs = stream.inputs(frame)
        pose,cold = stream.packed.live.reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.last is None:
            raise ValueError('Missing M1 scene start')
        k,e = (v.cuda(non_blocking=True) for v in inputs[:2])
        with torch.autocast('cuda',dtype=torch.float16):
            feature,_ = self.model.encoder(camera.normalize(frame.rgb.cuda()[None]),False)
        grid,_,_ = native.lift(self.model,feature.float(),k,e)
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        now = raw.float().softmax(-1).half().contiguous()
        previous,self.last = (now if cold else self.last),now
        pose = stream.path(*inputs[2:],pose)
        return stream.packed.t.kernel.predict((previous,now),pose,self.clock,first=cold)


def load(path,sha256,mode='fold'):
    net,family,_ = read(path,sha256)
    return Matched(net,mode) if family=='m1' else Runtime(net,family,mode)
