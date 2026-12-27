"""Inference-only PyTorch reproduction of FlashOcc R50 BEVStereo4DOCC (M2).

The public input clock is the current front-left camera. Images, calibrations
and features are ordered [current, previous, previous-previous]. Inputs are
six RGB rasters per time, already resized to 704x396 and cropped at y=140.
This module has no annotation input and does not import the training stack.
"""
from hashlib import sha256
from operator import index
from pathlib import Path
from typing import NamedTuple, Optional

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision.models.resnet import BasicBlock


SHA256 = '7f9da207d04ee4216cf894a2caa05755a2da9628feb630f58593661c7ed0e0f5'
CAMERAS = ('CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT')


def history_indices(scenes,i):
    """NuScenesDatasetBEVDet.get_adj_info uses the global index before scene fallback."""
    i = index(i)
    if not 0 <= i < len(scenes):
        raise IndexError('Missing current frame')
    candidates = (i,max(0,i-1),max(0,i-2))
    return tuple(j if scenes[i]==scenes[j] else i for j in candidates)


def normalize(rgb,device):
    """Match archive_v211.features, including the one RGB-to-BGR channel flip."""
    x = torch.as_tensor(rgb)
    if x.dtype!=torch.uint8 or x.shape!=(6,256,704,3):
        raise ValueError('Expected uint8 RGB [6,256,704,3] in FlashOcc order')
    x = x.to(device=device).flip(-1).permute(0,3,1,2).float()
    return ((x-x.new_tensor([123.675,116.28,103.53])[None,:,None,None])/
            x.new_tensor([58.395,57.12,57.375])[None,:,None,None])


class Geometry(NamedTuple):
    k: torch.Tensor             # [6,3,3], current intrinsics reused at all times
    sensor2key: torch.Tensor    # [2,6,4,4], both cameras projected directly into key ego
    curr2adj: torch.Tensor      # [2,6,4,4], temporal stereo in each camera's frame
    mlp: torch.Tensor           # [6,27], same camera controls for both depth predictions


def geometry(raw,clock='public',device='cpu'):
    """Use the per-exposure poses from registration_v197.Raw.frame. No label-time warp."""
    if len(raw)!=3 or clock not in ('public','lidar'):
        raise ValueError('Expected three frames and a known reference clock')
    world = torch.stack([torch.as_tensor(x['world'],dtype=torch.float64) for x in raw])
    sensor = torch.stack([torch.as_tensor(x['static'],dtype=torch.float64) for x in raw])
    k = torch.as_tensor(raw[0]['K'],dtype=torch.float32)
    if (world.shape!=(3,7,4,4) or sensor.shape!=(3,6,4,4) or k.shape!=(6,3,3)
            or not all(torch.isfinite(x).all() for x in (world,sensor,k))
            or not (k[:,[0,1],[0,1]]>0).all()):
        raise ValueError('Expected six calibrated camera exposures and one key LiDAR pose')
    # The public loader stores float32 translations before the double precision inversions.
    w,s = world[:,:6].float().double(),sensor.float().double()
    cv = (torch.linalg.inv(w[1:]@s[1:])@w[:2]@s[:2]).float()
    if clock=='public':
        key = (torch.linalg.inv(w[0,0])@w[:2]@s[:2]).float()
    else:
        # Optional sensitivity control. Keep the stereo poses fixed and only change BEV/MLP.
        key = (torch.linalg.inv(world[0,6])@world[:2,:6]@sensor[:2]).float()
    lens = k[:,[0,1,0,1],[0,1,2,2]]
    post = k.new_tensor([.44,0.,0.,0.,.44,-140.,1.,0.,0.,1.,1.]).expand(6,-1)
    mlp = torch.cat((lens,post,key[0,:,:3,:].reshape(6,12)),1)
    return Geometry(*(t.to(device=device) for t in (k,key,cv,mlp)))


def frustum(step):
    """Public SID samples. Both grids use endpoints and depth Z=1..44 metres."""
    if step not in (4,16):
        raise ValueError('Expected the stereo or BEV feature scale')
    d = torch.exp(torch.arange(88,dtype=torch.float32)/87*torch.log(torch.tensor(44.)))
    z,v,u = torch.meshgrid(d,torch.linspace(0.,255.,256//step),
                            torch.linspace(0.,703.,704//step),indexing='ij')
    return torch.stack((u,v,z),-1)


def unaugment(uvd):
    """Fold the inverse fixed test crop and resize into the shared homogeneous rays."""
    u,v,d = uvd.unbind(-1)
    scale = uvd.new_tensor(.44).reciprocal()
    return torch.stack((u*scale*d,(v+140.)*scale*d,d),-1)


def transform(rays,k,pose):
    """Map [uZ,vZ,Z] to a camera or the key ego. Batch the 3x3 products by camera."""
    matrix = pose[:,:3,:3]@torch.linalg.inv(k)
    points = rays.reshape(-1,3)@matrix.transpose(1,2)
    points += pose[:,None,:3,3]
    return points.reshape(len(k),*rays.shape)


def stereo_grid(rays,k,relative):
    """Current depth hypotheses sampled in the preceding same-camera feature image."""
    points = transform(rays,k,relative).reshape(len(k),-1,3)
    back = points[...,2] < 1.e-3
    uvz = points@k.transpose(1,2)
    grid = uvz[...,:2]/uvz[...,2:]
    grid.mul_(.44)
    grid[...,1].sub_(140.)
    grid.div_(grid.new_tensor([703.,255.])).mul_(2.).sub_(1.)
    grid.masked_fill_(back[...,None],-2.)
    return grid.reshape(len(k),*rays.shape[:-1],2)


def cost_volume(previous,current,grid):
    """Group-wise absolute differences and the original last-group bias test."""
    n,c,h,w = current.shape
    if (c%4 or c<4 or previous.shape!=current.shape or grid.ndim!=5
            or grid.size(0)!=n or grid.shape[2:]!=(h,w,2)):
        raise ValueError('Unmatched stereo inputs')
    d = grid.size(1)
    sample = grid.reshape(n,d*h,w,2)
    total = current.new_zeros(n,d,h,w)
    for start in range(0,c,4):
        warped = F.grid_sample(previous[:,start:start+4],sample,mode='bilinear',
                               padding_mode='zeros',align_corners=True).view(n,4,d,h,w)
        if start==c-4:
            # Public DepthNet checks channel 252, including valid, zero-valued activations.
            invalid = warped[:,0]==0
        total.add_(warped.sub_(current[:,start:start+4,None]).abs_().sum(1))
        del warped
    total.add_(invalid,alpha=5.)
    return total.neg_().softmax(1)


def pool(points,p,visual):
    """Replace BEVPoolV2 by an FP32 index sum in row Y, column X order."""
    n,d,h,w = p.shape
    if points.shape!=(*p.shape,3) or visual.shape[:1]+visual.shape[2:]!=(n,h,w):
        raise ValueError('Unmatched projection inputs')
    xyz = ((points-points.new_tensor([-40.,-40.,-1.]))/
           points.new_tensor([.4,.4,6.4])).long().reshape(-1,3)
    x,y,z = xyz.unbind(1)
    keep = ((x>=0)&(x<200)&(y>=0)&(y<200)&(z==0)).nonzero().flatten()
    column = (y*200+x).index_select(0,keep)
    ray = (keep//(d*h*w))*(h*w)+keep%(h*w)
    width = visual.size(1)
    features = visual.permute(0,2,3,1).reshape(-1,width).index_select(0,ray)
    weights = p.flatten().index_select(0,keep)
    out = p.new_zeros((40000,width))
    out.index_add_(0,column,features.mul_(weights[:,None]))
    return out.view(1,200,200,width).permute(0,3,1,2).contiguous()


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(27,256)
        self.fc2 = nn.Linear(256,256)

    def forward(self,x):
        return self.fc2(self.fc1(x).relu())[:,:,None,None]


class _SE(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_reduce = nn.Conv2d(256,256,1)
        self.conv_expand = nn.Conv2d(256,256,1)

    def forward(self,x,conditions):
        return x*self.conv_expand(self.conv_reduce(conditions).relu()).sigmoid()


class _Atrous(nn.Module):
    def __init__(self,rate):
        super().__init__()
        self.atrous_conv = nn.Conv2d(256,96,1 if rate==1 else 3,padding=0 if rate==1 else rate,
                                     dilation=rate,bias=False)
        self.bn = nn.BatchNorm2d(96)

    def forward(self,x):
        return self.bn(self.atrous_conv(x)).relu()


class _ASPP(nn.Module):
    def __init__(self):
        super().__init__()
        self.aspp1,self.aspp2,self.aspp3,self.aspp4 = (_Atrous(d) for d in (1,6,12,18))
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(256,96,1,bias=False),
                                             nn.BatchNorm2d(96),nn.ReLU())
        self.conv1 = nn.Conv2d(480,256,1,bias=False)
        self.bn1 = nn.BatchNorm2d(256)

    def forward(self,x):
        context = F.interpolate(self.global_avg_pool(x),size=x.shape[-2:],
                                mode='bilinear',align_corners=True)
        y = torch.cat([self.aspp1(x),self.aspp2(x),self.aspp3(x),self.aspp4(x),context],1)
        return self.bn1(self.conv1(y)).relu()


class _Depth(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce_conv = nn.Sequential(nn.Conv2d(256,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU())
        self.context_conv = nn.Conv2d(256,80,1)
        self.bn = nn.BatchNorm1d(27)
        self.depth_mlp,self.context_mlp = _MLP(),_MLP()
        self.depth_se,self.context_se = _SE(),_SE()
        self.cost_volumn_net = nn.Sequential(nn.Conv2d(88,88,3,stride=2,padding=1),nn.BatchNorm2d(88),
                                             nn.Conv2d(88,88,3,stride=2,padding=1),nn.BatchNorm2d(88))
        self.depth_conv = nn.Sequential(BasicBlock(344,256,downsample=nn.Conv2d(344,256,1)),
                                        BasicBlock(256,256),BasicBlock(256,256),
                                        _ASPP(),nn.Conv2d(256,88,1))

    def forward(self,fpn,meta,cost):
        m = self.bn(meta)
        x = self.reduce_conv(fpn)
        visual = self.context_conv(self.context_se(x,self.context_mlp(m)))
        depth = self.depth_se(x,self.depth_mlp(m))
        joint = torch.cat([depth,self.cost_volumn_net(cost)],1)
        return self.depth_conv(joint).softmax(1),visual


def _named(**layers):
    """Preserve all checkpoint keys, including the nonstandard cost_volumn_net spelling."""
    branch = nn.Module()
    for name,layer in layers.items():
        branch.add_module(name,layer)
    return branch


def _stage(cin,cout,stride,count):
    skip = nn.Conv2d(cin,cout,3,stride=stride,padding=1)
    return nn.Sequential(BasicBlock(cin,cout,stride,skip),*(BasicBlock(cout,cout) for _ in range(count-1)))


def _checkpoint(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
        if h.hexdigest()!=SHA256:
            raise ValueError('Expected the original FlashOcc R50 M2 stereo checkpoint')
        f.seek(0)
        return torch.load(f,map_location='cpu',weights_only=True)


class Image(NamedTuple):
    c2: torch.Tensor
    fpn: Optional[torch.Tensor]


class Stereo(nn.Module):
    """Official two-BEV, three-image R50 stereo graph. Frozen and FP32 only."""
    def __init__(self,source):
        super().__init__()
        checkpoint = _checkpoint(source)
        state = checkpoint['state_dict']
        self.img_backbone = resnet50()
        self.img_backbone.fc = nn.Identity()
        self.img_neck = _named(
            lateral_convs=nn.ModuleList([_named(conv=nn.Conv2d(c,256,1)) for c in (1024,2048)]),
            fpn_convs=nn.ModuleList([_named(conv=nn.Conv2d(256,256,3,padding=1))]))
        self.img_view_transformer = _named(depth_net=_Depth())
        self.pre_process_net = _named(layers=nn.Sequential(_stage(80,80,1,1)))
        self.img_bev_encoder_backbone = _named(layers=nn.Sequential(_stage(160,160,2,2),
                                                  _stage(160,320,2,2),_stage(320,640,2,2)))
        self.img_bev_encoder_neck = _named(
            conv=nn.Sequential(nn.Conv2d(800,512,3,padding=1,bias=False),nn.BatchNorm2d(512),nn.ReLU(),
                               nn.Conv2d(512,512,3,padding=1,bias=False),nn.BatchNorm2d(512),nn.ReLU()),
            up2=nn.Sequential(nn.Upsample(scale_factor=2,mode='bilinear',align_corners=True),
                              nn.Conv2d(512,256,3,padding=1,bias=False),nn.BatchNorm2d(256),nn.ReLU(),
                              nn.Conv2d(256,256,1)))
        self.occ_head = _named(final_conv=_named(conv=nn.Conv2d(256,256,3,padding=1)),
                               predicter=nn.Sequential(nn.Linear(256,512),nn.Softplus(),nn.Linear(512,288)))
        if len(state)!=562 or set(state)!=set(self.state_dict()):
            raise ValueError('Unexpected M2 module inventory')
        self.load_state_dict(state,strict=True)
        self.signature = dict(checkpoint=SHA256,epoch=int(checkpoint['epoch']),
                              updates=int(checkpoint['updates']),tensors=len(state))
        self.register_buffer('coarse',unaugment(frustum(16)),persistent=False)
        self.register_buffer('fine',unaugment(frustum(4)),persistent=False)
        self.requires_grad_(False).eval()

    @property
    def device(self):
        return self.coarse.device

    def _check(self):
        if self.training or self.coarse.dtype!=torch.float32:
            raise ValueError('Stereo requires eval() and FP32 parameters')

    @torch.inference_mode()
    def encode(self,rgb,*,reference=False):
        """Compute one six-view frame once. The oldest reference only needs C2."""
        self._check()
        with torch.autocast(device_type=self.device.type,enabled=False):
            x = normalize(rgb,self.device)
            b = self.img_backbone
            c2 = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(x)))))
            if reference:
                return Image(c2,None)
            c4 = b.layer3(b.layer2(c2))
            c5 = b.layer4(c4)
            neck = self.img_neck
            a = neck.lateral_convs[0].conv(c4)
            b = neck.lateral_convs[1].conv(c5)
            fpn = neck.fpn_convs[0].conv(a+F.interpolate(b,size=a.shape[-2:],mode='nearest'))
            return Image(c2,fpn)

    def lift(self,views,calib,i):
        """i=1 uses the oldest reference. i=0 uses the preceding keyframe."""
        current,fpn = views[i]
        prev = views[i+1][0]
        # Bound the working set on a single-threaded CPU. No change to channel reductions.
        size = 1 if self.device.type=='cpu' else 6
        chunks = []
        for start in range(0,6,size):
            c = slice(start,start+size)
            grid = stereo_grid(self.fine,calib.k[c],calib.curr2adj[i,c])
            chunks.append(cost_volume(prev[c],current[c],grid))
            del grid
        cost = torch.cat(chunks) if len(chunks)>1 else chunks[0]
        p,x = self.img_view_transformer.depth_net(fpn,calib.mlp,cost)
        points = transform(self.coarse,calib.k,calib.sensor2key[i])
        return self.pre_process_net.layers(pool(points,p,x))

    def spatial(self,bev):
        """The checkpoint consumes [past,current] and predicts logits in X,Y,Z,class order."""
        stages = self.img_bev_encoder_backbone.layers
        small = stages[0](bev)
        deep = stages[2](stages[1](small))
        neck = self.img_bev_encoder_neck
        high = F.interpolate(deep,scale_factor=4,mode='bilinear',align_corners=True)
        latent = neck.up2(neck.conv(torch.cat((small,high),1)))
        hidden = self.occ_head.final_conv.conv(latent).relu().permute(0,3,2,1)
        return self.occ_head.predicter(hidden).reshape(len(bev),200,200,16,18)

    @torch.inference_mode()
    def decode(self,features,raw,clock='public'):
        """Reuse camera features only. Depth and pooling both depend on the current window."""
        self._check()
        if len(features)!=3:
            raise ValueError('Expected features [t,t-1,t-2]')
        for i,(c2,fpn) in enumerate(features):
            if c2.shape!=(6,256,64,176) or c2.dtype!=torch.float32 or c2.device!=self.device:
                raise ValueError('Expected six C2 feature maps on the model device')
            if i<2 and (fpn is None or fpn.shape!=(6,256,16,44)
                        or fpn.dtype!=torch.float32 or fpn.device!=self.device):
                raise ValueError('The current and preceding keyframe both require FPN features')
        with torch.autocast(device_type=self.device.type,enabled=False):
            calib = geometry(raw,clock,self.device)
            parts = [self.lift(features,calib,i) for i in (1,0)]
            return self.spatial(torch.cat(parts,1))[0]

    @torch.inference_mode()
    def forward(self,rgb,raw,clock='public'):
        if len(rgb)!=3:
            raise ValueError('Expected RGB [t,t-1,t-2]')
        oldest = self.encode(rgb[2],reference=True)
        previous = self.encode(rgb[1])
        current = self.encode(rgb[0])
        return self.decode((current,previous,oldest),raw,clock)
