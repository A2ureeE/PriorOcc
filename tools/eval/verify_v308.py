"""Compare a sparse incremental write and the fused projection on the same image features."""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v308 as online, bench_v278 as ref, fit_v304 as select

x,t,c,require = ref.x,ref.t,ref.c,ref.require
layer = select.base.layer


@torch.inference_mode()
def verify(net,smoke):
    train,_ = x.f.labels.open_train()
    pyramid = ref.use.taps.read('pyramid')
    students,heads,constant = select.setup(net,list(range(242)),[],-1)
    streams = [online.Stream(net,s) for s in t.SEEDS]
    rows = []
    for j in ([2] if smoke else sorted(train.anchors)[::9]):
        base,k,e = c.frame(train,j)
        image = pyramid[j].cuda()
        stream = streams[j%2]
        torch.testing.assert_close(stream.beta,constant[0].tanh(),atol=0.,rtol=0.)
        for key,w in students['height'].state_dict().items():
            torch.testing.assert_close(stream.student.state_dict()[key],w,atol=0.,rtol=0.)
        frame = torch.stack([base,image]),k,e
        pack = layer.prepare(net,frame,students,True)
        raw = layer.write(pack,'constant',constant)
        mat,cam = layer.field.decompose(net,layer.trained.occupancy.model_defs.NoPrior(),*frame)
        i,d,_,valid = layer.geom.restrict(mat.sites,mat.physical,mat.valid,mat.loc)
        xyz = t.space.frustum(k,e)
        full = mat.p.flatten().index_select(0,t.space.locations(xyz).depth).double().sum()
        small = mat.p.flatten().index_select(0,mat.sites.depth).double().sum()
        exact = (full/small).float()
        target = raw*(exact/mat.scale).view(1,1,1,1)
        grid,shift,cue,actual,near,change,mask = stream.grid(base,image,k,e,True)
        physical = cam.p*mat.physical
        plan = layer.field.visual.companion.pair(physical,mat.z.softmax(1),x.o.flatten(mat.x),
                                                 layer.field.visual.lift.VIEW,'blind').allocation
        expected = layer.balance(cam.p*valid,plan.share)
        support = float((actual-physical).abs().max())
        amount = float((plan.amount-near).abs().max())
        local = float((expected-change).abs().max())
        transfer = float(change.sum(1).abs().max())
        error = float((grid-target).norm()/target.norm())
        legacy = float((grid-raw).norm()/raw.norm())
        prior = float((cue[:,:17]-pack.cue[:,:17]).abs().max())
        source = net.spatial(target)[0]
        control = heads[j%2][1].volume(source,pack.cue,2)
        same = online.fast.ev.adjust(source,shift)
        predicted = online.fast.ev.adjust(net.spatial(grid)[0],shift)
        drift = float((control-same).abs().max())
        gap = float((control.float()-predicted.float()).abs().mean())
        flip = int((control.argmax(-1)!=predicted.argmax(-1)).sum())
        row = dict(j=int(j),seed=j%2,atoms=len(i),support=support,amount=amount,local=local,total=transfer,
                   error=error,legacy=legacy,prior=prior,posterior_max=drift,posterior_mean=gap,flip=flip)
        print(row,flush=True)
        require(torch.isfinite(predicted).all() and support<1.e-6 and amount<3.e-6 and local<3.e-6 and
                transfer<3.e-6 and error<5.e-5 and prior<=.001 and drift<.002 and gap<2.e-6 and flip<128,
                'Projection failed spatial or posterior equivalence checks')
        rows.append(row)
    return rows


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    net,_ = c.models(args.source)
    results = verify(net,args.smoke)
    paths = [Path(__file__),Path(online.__file__),Path(online.fast.__file__),Path(layer.__file__),
             online.weights.ROOT/'record.json']
    meta = dict(smoke=args.smoke,rows=results,source=net.signature['checkpoint'],
                inputs={str(p):online.weights.digest(p) for p in paths})
    args.out.mkdir(parents=True)
    (args.out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
