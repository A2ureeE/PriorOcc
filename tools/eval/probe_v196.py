"""Score the same physical training quadrant hits on alternative camera rasters.

Read only the six mini training scenes. No weight updates, masks at inference
or post hoc sample selection by model output.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
from contextlib import nullcontext

import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as c, train_camera_mini as t

ar = c.ar
COUNTS = ['n','base_near','base_depth_p','depth_near','depth_p','anchor_hit','anchor_p',
          'conditional_hit','conditional_p','joint_p','retained','conditional_brier']
SUBSETS = ('common','one_class','mixed','movable','pedestrian','car','truck','ground','flat_crossing')
MOVABLE = (2,3,4,5,6,7,9,10)


def project(pixel,quadrant,grid):
    """The image edge-coordinate is (8 +- 4) + 16j, horizontally unchanged."""
    height,top,_ = c.GRIDS[grid]
    y = (pixel//44)%16
    y_edge = 16*y+4+8*(quadrant%2)
    row = ((y_edge*height-top*256)//(256*16)).long()
    return pixel+44*(row-y),(row>=0)&(row<16)


def support(pts,gt,mask):
    d,cls = t.b.surface.quadrant_hits(pts,gt,mask,t.b.GRID_CFG)
    quad,pix = (cls>=0).nonzero(as_tuple=True)
    common = torch.stack([project(pix,quad,k)[1] for k in ('stretch','center','bottom')]).all(0)
    quad,pix = quad[common],pix[common]
    y = cls[quad,pix]
    depth = d[quad,pix]
    mixed = ((cls[:,pix]>=0)&(cls[:,pix]!=y)).any(0)
    dynamic = torch.stack([y==cl for cl in MOVABLE]).any(0)
    ground = (y>=11)&(y<=14)
    multi = ((cls[:,pix]>=11)&(cls[:,pix]<=14)).any(0)
    masks = torch.stack([torch.ones_like(mixed),~mixed,mixed,dynamic,y==7,y==4,y==10,ground,multi&dynamic])
    return (quad,pix,y,depth),masks


def measures(spatial,fpn,base,pixel,depth,truth):
    x = spatial.depth_conv(fpn.float())
    p,sv,alpha,u,v = spatial.lifter.forward_marginal(x[:,:88],x[:,88:])
    cam,cell = pixel//704,pixel%704
    prob = spatial.lifter.compute_live_joint_q(sv,None,alpha,u,v,cam,depth,pixel,cell,88,704)
    anchor = sv.movedim(1,-1).reshape(-1,17)[pixel].softmax(-1)
    valid = torch.arange(len(truth),device=p.device)
    def depth_vote(v):
        q = v.movedim(1,-1).reshape(-1,88)[pixel]
        return (q.argmax(1)-depth).abs()<=1,q[valid,depth]
    baseline,base_p = depth_vote(base)
    near,mass = depth_vote(p)
    assigned = prob[valid,truth]
    keep = (mass>(1/88))|(p.argmax(1).flatten()[pixel]==depth)
    return torch.stack([torch.ones_like(mass),baseline,base_p,near,mass,
                        anchor.argmax(1)==truth,anchor[valid,truth],prob.argmax(1)==truth,assigned,
                        mass*assigned,keep,prob.square().sum(1)-2*assigned+1],dim=-1)


def collect(pack,data):
    table = {}
    checksum = sha256()
    for i in data.ids:
        r = data.rows[i]
        pts = ar.adapter.frustum(r['s2e'][None,-1],r['K'][None,-1],'cpu')
        values,masks = support(pts,r['gt'][0],r['mask'][0].bool())
        checksum.update(r['token'].encode())
        for value in (*values,masks):
            checksum.update(value.numpy().tobytes())
        table[i] = values,masks
    return table,checksum.hexdigest()


@torch.inference_mode()
def main(opts):
    c.ensure(not opts.out.exists(),'Use a new output')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = opts.device
    pack = t.b.input_cache(ar.BASE,mmap=True)
    train,_ = t.b.scene_split(pack['scenes'],5)
    states,models = [],[]
    for seed in (0,1):
        path,*_ = t.origin(seed,pack,train)
        model = ar.core.CameraStudentCore(t.BASE_MODEL,ar.BACKBONE)
        model.spatial.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        models.append(model.spatial.eval().to(device))
        states.append(ar.digest(path))
    encoder = model.encoder.eval().to(device)
    w,b = (v.float().to(device) for v in (pack['depth_w'],pack['depth_b']))
    del model
    data = ar.Windows(pack,'train')
    if opts.smoke:
        data.ids = data.ids[:1]
    table,checksum = collect(pack,data)
    print('Targets',len(table),checksum,flush=True)
    del data
    meta = c.read_meta(opts.root)
    result = []
    for grid in c.GRIDS:
        modes = [key for key,(g,_) in c.POLICIES.items() if g==grid]
        data = c.Windows(pack,'train',modes[0],root=opts.root,verify=True)
        totals = defaultdict(lambda:torch.zeros(len(SUBSETS),len(COUNTS),device=device,dtype=torch.float64))
        for i,((quad,pix,y,d),mask) in table.items():
            scene = pack['scenes'][i]
            pixel,common = project(pix,quad,grid)
            if not common.all():
                raise ValueError('Different physical targets')
            pm,ym,dm,vm = [s.to(device) for s in (pixel,y,d,mask)]
            rgb = data.rows[i]['rgb'][1].to(device)
            for mode in modes:
                views = rgb.flip(-1) if c.POLICIES[mode][1] else rgb
                x = ar.adapter.normalize_views(views[None],device)
                with (torch.autocast('cuda',dtype=torch.bfloat16) if x.is_cuda else nullcontext()):
                    feat = encoder.encode(x,return_scales=False)
                base = F.conv2d(feat.float(),w[:88],b[:88]).softmax(1)
                for seed,spatial in enumerate(models):
                    values = measures(spatial,feat,base,pm,dm,ym)
                    totals[scene,mode,seed].add_(vm.double()@values.double())
        for (scene,mode,seed),matrix in totals.items():
            for name,vals in zip(SUBSETS,matrix.cpu().tolist()):
                result.append(dict(scene=scene,mode=mode,seed=seed,group=name,**dict(zip(COUNTS,vals))))
        del data
        print(grid,len(result),flush=True)
    for name in SUBSETS:
        c.ensure(len({sum(x['n'] for x in result if x['group']==name and x['mode']==m and x['seed']==s)
                      for m in c.POLICIES for s in (0,1)})==1,'Changed denominator')
    opts.out.mkdir(parents=True,exist_ok=False)
    with (opts.out/'probes.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,list(result[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(result)
    info = dict(smoke=opts.smoke,device=str(device),torch=torch.__version__,models=states,targets=checksum,
                count=len(table),archive=meta['archive'],camera=meta['camera'],inputs=ar.digest(opts.root/'inputs.json'),
                source=ar.digest(Path(__file__)),backbone=ar.digest(ar.BACKBONE))
    (opts.out/'inputs.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=c.CACHE)
    main(p.parse_args())
