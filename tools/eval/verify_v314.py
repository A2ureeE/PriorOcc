"""Pair the trainable batched projection with the actual streaming implementation."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import projection as view
from tools.eval import stream_v308 as online, bench_v278 as ref

x,t,c,require = ref.x,ref.t,ref.c,ref.require
digest = ref.digest


def restore(net):
    online_model = online.Stream(net)
    modules,channel,_ = online.weights.load(0,net.signature['checkpoint'],device='cpu')
    module = view.Projection()
    module.net.load_state_dict(modules['student'].net.state_dict(),strict=True)
    with torch.no_grad():
        module.channel.copy_(channel)
    return module.cuda(),online_model


def example(data,pyramid,indices):
    groups = [c.frame(data,j) for j in indices]
    u,k,e = [torch.cat(rows) for rows in zip(*groups)]
    h = torch.cat([pyramid[j].cuda() for j in indices])
    return u,h,k,e


@torch.no_grad()
def verify(net,student,live,frame,indices):
    u,h,k,e = frame
    xyz = view.frustum(k,e)
    torch.testing.assert_close(xyz,t.space.frustum(k,e),atol=0.,rtol=0.)
    depth,feature = t.space.distributions(net,u)
    grid,cue = student(xyz,depth,feature,h)
    checks = []
    for b,j in enumerate(indices):
        sl = slice(6*b,6*b+6)
        reference,shift,joint = live.grid(u[sl],h[sl],k[b:b+1],e[b:b+1],keep=True)
        a,guess = grid[b:b+1],cue[b].half()
        difference = float((reference-a).norm()/reference.norm())
        hint = float((joint[:,:17]-guess).abs().max())
        predicted = live.mod.volume(net.spatial(a)[0],torch.nn.functional.pad(guess,(0,3)),2)
        target = online.fast.ev.adjust(net.spatial(reference)[0],shift)
        error = float((predicted.float()-target.float()).abs().mean())
        changed = int((predicted.argmax(-1)!=target.argmax(-1)).sum())
        require(difference<5.e-5 and hint<=.001 and error<5.e-6 and changed<128,
                f'Unmatched projection {j}: {difference} {hint} {error} {changed}')
        checks.append(dict(j=j,bev=difference,prior=hint,mean=error,flip=changed))
    return checks


def backward(net,student,frame):
    u,h,k,e = frame
    train = [x.detach().requires_grad_() for x in (u,h)]
    a,b = t.space.distributions(net,train[0])
    a.retain_grad()
    b.retain_grad()
    torch.cuda.reset_peak_memory_stats()
    g,s = student(view.frustum(k,e),a,b,train[1])
    # This is a connectivity test, not a task-specific optimizer step.
    loss = g.square().mean()+s.mean()
    loss.backward()
    selected = dict(fpn=train[0],pyramid=train[1],depth=a,visual=b,**dict(student.named_parameters()))
    norm = {k:float(v.grad.norm()) for k,v in selected.items()}
    require(all(v.grad is not None and v.grad.isfinite().all() and norm[k]>0 for k,v in selected.items()),
            'Broken backward')
    return dict(norm=norm,peak=torch.cuda.max_memory_allocated()/2**20)


def main(args):
    require(not args.out.exists(),'New output required')
    model,_ = c.models(args.source)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    student,live = restore(model)
    data,_ = x.f.labels.open_train()
    pyramid = ref.use.taps.read('pyramid')
    which = sorted(data.anchors)[::9]
    rows = []
    for start in range(0,len(which),4):
        ids = which[start:start+4]
        frame = example(data,pyramid,ids)
        if start==0:
            report = backward(model,student,frame)
            print('projection backward',report,flush=True)
        rows += verify(model,student,live,frame,ids)
        print(ids,rows[-1],flush=True)
    files = [Path(__file__),Path(view.__file__),Path(online.__file__),Path(online.fast.__file__),
             online.weights.ROOT/'record.json']
    info = dict(source=model.signature['checkpoint'],device=torch.cuda.get_device_name(),
                checks=rows,backward=report,inputs={str(p):digest(p) for p in files})
    args.out.mkdir(parents=True)
    (args.out/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
