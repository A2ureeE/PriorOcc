"""Optional eval-only fusion and capture. No calibration or labels are cached."""
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval
from torchvision.models.resnet import BasicBlock, Bottleneck


def fold(model):
    if model.training:
        raise ValueError('Evaluation only')
    pairs = []
    for module in model.modules():
        if isinstance(module,nn.Sequential):
            keys = list(module._modules)
            for left,right in zip(keys,keys[1:]):
                if isinstance(getattr(module,left),nn.Conv2d) and isinstance(getattr(module,right),nn.BatchNorm2d):
                    pairs.append((module,left,right))
        if isinstance(module,(BasicBlock,Bottleneck)):
            for slot in range(1,4 if isinstance(module,Bottleneck) else 3):
                key = str(slot)
                if isinstance(getattr(module,'bn'+key),nn.BatchNorm2d):
                    pairs.append((module,'conv'+key,'bn'+key))
    if len(pairs)!=sum(isinstance(m,nn.BatchNorm2d) for m in model.modules()) or not pairs:
        raise ValueError('Not all batch statistics have a matching convolution')
    for module,left,right in pairs:
        conv,bn = getattr(module,left),getattr(module,right)
        if conv.weight.dtype!=torch.float32 or bn.training or conv.training or not bn.track_running_stats:
            raise ValueError('Expected frozen full precision statistics before inference casting')
    for module,left,right in pairs:
        setattr(module,left,fuse_conv_bn_eval(getattr(module,left),getattr(module,right)))
        setattr(module,right,nn.Identity())
    return len(pairs)


class Capture:
    """Single-stream graph replay for the two fixed-shape stateless image functions.

    Outputs are scratch buffers. They must be consumed in-stream before
    the next call. All temporal memory and returned labels lie outside.
    """
    def __init__(self,fn):
        self.fn = fn
        self.graph = None
        self.calls = 0

    def initialize(self,x,args):
        if not (x.is_cuda and torch.is_inference_mode_enabled() and torch.is_autocast_enabled('cuda')):
            raise ValueError('Graph capture requires CUDA autocast and inference mode')
        self.args = args
        self.x = torch.empty_like(x,memory_format=torch.preserve_format)
        self.x.copy_(x)
        auxiliary = torch.cuda.Stream(device=x.device)
        auxiliary.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(auxiliary):
            for _ in range(3):
                self.fn(self.x,*args)
        torch.cuda.current_stream(x.device).wait_stream(auxiliary)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=auxiliary):
            self.output = self.fn(self.x,*args)

    def __call__(self,x,*args):
        if self.graph is None:
            self.initialize(x,args)
        if (x.shape!=self.x.shape or x.dtype!=self.x.dtype or x.device!=self.x.device
                or args!=self.args or not torch.is_inference_mode_enabled()):
            raise ValueError('Static graph signature changed')
        self.x.copy_(x)
        self.graph.replay()
        self.calls += 1
        return self.output


def capture(model):
    if model.training:
        raise ValueError('Evaluation only')
    key = 'encode' if hasattr(model.encoder,'encode') else 'forward'
    camera = Capture(getattr(model.encoder,key))
    space = Capture(model.spatial)
    if key=='encode':
        def run(x,*,return_scales=False):
            if return_scales:
                raise ValueError('Fixed features only')
            return camera(x)
        model.encoder.encode = run
    else:
        model.encoder.forward = camera
    model.spatial = space
    return camera,space
