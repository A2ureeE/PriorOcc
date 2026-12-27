"""Frozen M1-format weights, using a transparent single-frame PyTorch reference.

The original BEV-pooling extension is replaced by a sum with the same x/y
convention. Use only the checkpoint bound to the project inventory. None
of the new student's temporal heads or supervision enter this reference.
"""
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.resnet import BasicBlock

from tools.eval import registration_v197 as reg, rgb_archive as ar
from tools.eval.eval_real_nuscenes_mini import FrozenFlashOccBackbone

require = reg.require
MODES = ('public','floor','lidar','lidar_floor','cell','student')


def substate(state,prefix):
    return {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}


class Reference(nn.Module):
    def __init__(self,source):
        super().__init__()
        self.signature = reg.verify_source(Path(source))
        weights = torch.load(Path(source),map_location='cpu',weights_only=True)['state_dict']
        self.encoder = FrozenFlashOccBackbone(ar.BACKBONE)
        self.depth = nn.Conv2d(256,152,1)
        blocks = []
        for cin in (64,128,256):
            down = nn.Conv2d(cin,cin*2,3,stride=2,padding=1)
            blocks.append(nn.Sequential(BasicBlock(cin,2*cin,2,down),BasicBlock(2*cin,2*cin)))
        self.stages = nn.Sequential(*blocks)
        self.combine = nn.Sequential(nn.Conv2d(640,512,3,padding=1,bias=False),nn.BatchNorm2d(512),
                                     nn.ReLU(),nn.Conv2d(512,512,3,padding=1,bias=False),
                                     nn.BatchNorm2d(512),nn.ReLU())
        self.upsample = nn.Sequential(nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True),
                                      nn.Conv2d(512,256,3,padding=1,bias=False),nn.BatchNorm2d(256),
                                      nn.ReLU(),nn.Conv2d(256,256,1))
        self.final = nn.Conv2d(256,256,3,padding=1)
        self.head = nn.Sequential(nn.Linear(256,512),nn.Softplus(),nn.Linear(512,288))
        components = ((self.depth,'img_view_transformer.depth_net.'),
                      (self.stages,'img_bev_encoder_backbone.layers.'),
                      (self.combine,'img_bev_encoder_neck.conv.'),
                      (self.upsample,'img_bev_encoder_neck.up2.'),
                      (self.final,'occ_head.final_conv.conv.'),
                      (self.head,'occ_head.predicter.'))
        used = 324
        for layer,prefix in components:
            state = substate(weights,prefix)
            layer.load_state_dict(state,strict=True)
            used += len(state)
        require(used==len(weights)==len(self.state_dict())==430 and
                torch.equal(self.encoder.depth_w,self.depth.weight) and
                torch.equal(self.encoder.depth_b,self.depth.bias),'Unmapped tensor')
        self.requires_grad_(False).eval()

    def image(self,views):
        if self.training or views.shape!=(6,256,704,3) or views.dtype!=torch.uint8:
            raise ValueError('Expected one six-view raster with channel order already set')
        x = ar.adapter.normalize_views(views[None],self.depth.weight.device)
        y = self.depth(self.encoder.encode(x,return_scales=False))
        return y[:,:88].float().softmax(1),y[:,88:].float()

    def spatial(self,bev):
        a = self.stages[0](bev)
        deep = self.stages[2](self.stages[1](a))
        merged = torch.cat([a,F.interpolate(deep,scale_factor=4,mode='bilinear',align_corners=True)],1)
        large = self.upsample(self.combine(merged))
        hidden = self.final(large).relu().permute(0,3,2,1)
        return self.head(hidden).reshape(len(large),200,200,16,18)


def calibration(raw,mode,device):
    """Use the front-left observation as key ego for the public path."""
    if mode not in MODES:
        raise ValueError('Unknown reference transform')
    world = torch.as_tensor(raw['world'],device=device,dtype=torch.float32)
    static = torch.as_tensor(raw['static'],device=device,dtype=torch.float32)
    k = torch.as_tensor(raw['K'],device=device,dtype=torch.float32)
    require(world.shape==(7,4,4) and static.shape==(6,4,4) and k.shape==(6,3,3),'Camera order')
    if mode in ('public','floor'):
        poses = (torch.linalg.inv(world[0].double())@world[:6].double()@static.double()).float()
    else:
        poses = torch.as_tensor(raw['s2e'],device=device,dtype=torch.float32)
    return k,poses


def frustum(raw,mode,device):
    k,poses = calibration(raw,mode,device)
    if mode in ('cell','student'):
        stretch = reg.intrinsics(raw['K'],'full' if mode=='student' else 'bottom')
        K = torch.as_tensor(stretch,device=device,dtype=torch.float32)
        return ar.adapter.frustum(poses[None],K[None],device)
    # Camera (u,v) endpoints and lower edges of the 88 range intervals.
    d,v,u = torch.meshgrid(torch.arange(1.,45.,.5,device=device),
                           torch.linspace(0.,255.,16,device=device),
                           torch.linspace(0.,703.,44,device=device),indexing='ij')
    units = torch.stack([u*(1./.44)*d,(v+140.)*(1./.44)*d,d],-1)
    ray = poses[:,:3,:3]@torch.linalg.inv(k)
    xyz = units.view(1,-1,3)@ray.transpose(1,2)+poses[:,None,:3,3]
    return xyz.reshape(6,88,16,44,3)


def pool(points,p,feat,*,truncate):
    """Sparse sum without a D x C feature volume, output in row Y, column X."""
    n,d,h,w = p.shape
    channels = feat.size(1)
    require(points.shape==(n,d,h,w,3) and feat.shape==(n,channels,h,w),'Wrong camera shape')
    coord = (points-points.new_tensor([-40.,-40.,-1.]))/points.new_tensor([.4,.4,6.4])
    pos = (coord if truncate else coord.floor()).long().reshape(-1,3)
    x,y,z = pos.unbind(1)
    good = (x>=0)&(x<200)&(y>=0)&(y<200)&(z==0)
    at = good.nonzero().flatten()
    xy = (y*200+x).index_select(0,at)
    pixel = (at//(d*h*w))*(h*w)+at%(h*w)
    feat = feat.permute(0,2,3,1).reshape(-1,channels)
    wgt = p.flatten().index_select(0,at)
    result = feat.new_zeros((40000,channels))
    result.index_add_(0,xy,feat.index_select(0,pixel)*wgt[:,None])
    return result.view(1,200,200,channels).permute(0,3,1,2).contiguous()


def logits(model,raw,features,mode):
    p,feat = features
    points = frustum(raw,mode,p.device)
    bev = pool(points,p,feat,truncate=mode in ('public','lidar'))
    return model.spatial(bev)[0]
