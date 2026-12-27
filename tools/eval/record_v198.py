"""Read the frozen v174 vehicle movement once, without scoring annotations.

All touched target pillars are queried at all 16 heights. Save the actual
debit/receipt before projection, the original and moved classifications,
and two views of latent ground. A later process verifies these against the
v190 cache and joins visibility, trajectories and labels for scoring only.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import record_v190 as old
from tools.eval import proposal_v182 as prop

prior,base,ar,stats = old.prior,old.base,old.ar,old.stats
tp = prior.full.m.tp


def ledger(now,xy,velocity,patch,k):
    """Recover actual v174 forward debits and arrivals, including collisions.

    Do not infer a departure from a net posterior change. A vehicle can
    move out as another vehicle enters the same column or even voxel.
    """
    lookup,result,meta = patch
    v = torch.as_tensor(velocity,dtype=torch.float32)
    room = tp.matched_weight(now,xy,v,k,torch.ones(len(xy)))
    delta = torch.round(v*(.5*k/tp.probe.STEP)).long()
    peak,cls = now[xy[:,0],xy[:,1]].max(-1)
    mass = peak*(room*(cls==4))
    ok = (mass>0.).any(1)
    src = xy[ok]
    dst = src+delta[ok]
    ids = (lookup[:-1]>=0).nonzero().flatten()
    if (not torch.equal(lookup[ids],torch.arange(len(result))) or lookup[-1]!=-1 or
        (dst<0).any() or (dst>=200).any() or not delta[ok].ne(0).any(1).all()):
        raise ValueError('Invalid movement ledger')
    a,b = (lookup[x[:,0]*200+x[:,1]] for x in (src,dst))
    if (a<0).any() or (b<0).any():
        raise ValueError('Unregistered source or destination')
    debit = now.new_zeros(len(result),16)
    debit[a] = mass[ok]
    incoming = torch.zeros_like(debit).index_add_(0,b,mass[ok])
    original = now.reshape(-1,16,18)[ids]
    cap = original[...,17]+debit
    arrival = incoming*(cap/incoming.clamp_min(1.e-8)).clamp_max_(1.)
    if (not torch.allclose(original[...,4]+(arrival-debit),result[...,4],rtol=1.e-6,atol=1.e-7)
        or not torch.allclose((cap-arrival).clamp_min(0.),result[...,17],rtol=1.e-6,atol=1.e-7)
        or not np.allclose([float(debit.sum()),float(arrival.sum())],
                           [meta['debit'],meta['delivered']],rtol=1.e-5,atol=1.e-5)):
        raise ValueError('Action differs from the frozen short control')
    return debit,arrival


def perimeter(raw,cols):
    """At each height, count votes for every ground type around a source.

    The perimeter lies 0.8 to 1.13 m away. Out-of-grid neighbours abstain.
    """
    a,b = np.mgrid[-2:3,-2:3]
    ok = np.maximum(abs(a),abs(b))==2
    x = cols[:,None]//200+torch.as_tensor(a[ok])
    y = cols[:,None]%200+torch.as_tensor(b[ok])
    valid = (x>=0)&(x<200)&(y>=0)&(y<200)
    labels = raw[x.clamp(0,199),y.clamp(0,199)].float().argmax(-1)
    votes = ((labels[...,None]==torch.arange(11,15)) & valid[:,:,None,None]).sum(1)
    return votes.numpy().astype(np.uint8)


def context(head,previous,current,table,patch,k,debit,arrival):
    lookup,_,_ = patch
    ids = lookup[table[:,0]]
    col = (ids>=0).nonzero().flatten()
    levels = torch.arange(16)
    sites = (col[:,None]*16+levels).flatten()
    if not len(col):
        labels = np.empty((2,0,16),np.uint8)
    else:
        out = prior.predict(head,(previous,current),table,sites,k,{'forward':patch})
        labels = np.stack([out[m] for m in old.OUTPUTS]).reshape(2,len(col),16).astype(np.uint8)
    a,b = table[col,:2].T.long()
    now = current.view(-1,16,18)[a]
    history = previous.view(-1,16,18)[b.clamp_min(0)]
    earlier = history.float().argmax(-1).numpy().astype(np.uint8)
    earlier[b.numpy()<0] = 255
    chosen = ids[col]
    return dict(columns=col.numpy().astype(np.int32),source=a.numpy().astype(np.int32),
        previous=b.numpy().astype(np.int32),labels=labels,
        debit=debit[chosen].numpy(),arrival=arrival[chosen].numpy(),
        old=earlier,center=now.float().argmax(-1).numpy().astype(np.uint8),
        old_ground=(history[...,11:15]*(b>=0)[:,None,None]).numpy(),
        center_ground=now[...,11:15].numpy(),ring=perimeter(current,a))


def capture(model,row,current,previous,odom,plans):
    raw,part,peak = current
    old_raw,old_part,old_peak = previous
    pose = ar.fp.tr.fc.planar(row['prev2cur'][-1].numpy())
    velocity = prior.velocity(part,old_part,peak,old_peak,pose,float(row['gaps'][-1]))
    xy = torch.as_tensor(prop.coordinates(part),dtype=torch.long)
    now = tp.normalized(raw)
    if not torch.equal(xy,prior.sparse.selected(now)[1]):
        raise ValueError('Source coordinates differ from v174')
    results,counts = {},[]
    for k in (1,2):
        patch = plans[k]['forward']
        debit,arrival = ledger(now,xy,velocity,patch,k)
        table = ar.fp.indices(odom,k,200,200,'cpu')
        x = context(model.head,old_raw,raw,table,patch,k,debit,arrival)
        results.update({name+'_'+str(k):v for name,v in x.items()})
        spend,receive = (x[q]>0 for q in ('debit','arrival'))
        leave,enter = spend.any(1),receive.any(1)
        counts.append((k,len(x['columns']),int(leave.sum()),int(enter.sum()),int((leave&enter).sum()),
                      int((spend&receive).sum()),float(debit.sum()),float(arrival.sum())))
    return results,counts


@torch.inference_mode()
def run(root,cache,seed):
    folder,archive = root/f'seed_{seed}',cache/f'seed_{seed}'
    if folder.exists() or (archive.exists() and any(archive.iterdir())):
        raise FileExistsError((folder,archive))
    tic = monotonic()
    pack,groups,ids,files,entries = base.load_split()
    manifest = json.loads(base.MANIFEST.read_text())
    for rec in manifest['shards']:
        if rec['phase']=='test' and base.digest(ar.ROOT/rec['name'])!=rec['sha256']:
            raise ValueError('Changed camera shard')
    state,meta = prior.replay.checkpoint('reflect',seed)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    files_used = (__file__,old.__file__,prop.__file__,prior.__file__,prior.sparse.__file__,
        prior.full.__file__,prior.full.change.__file__,prior.full.shape.__file__,tp.__file__,
        ar.__file__,ar.fp.__file__,ar.core.__file__,prior.replay.__file__,base.__file__,
        stats.__file__,base.MANIFEST)
    inputs = {str(p):stats.digest(Path(p)) for p in files_used}
    rows = []
    archive.mkdir(parents=True,exist_ok=True)
    for duo in groups:
        for seq in duo:
            previous = None
            scene = pack['scenes'][seq[0]]
            for j,i in enumerate(seq):
                # Only need the history before the last legal forecast.
                if j>=len(seq)-4:
                    break
                row = base.window(i,entries,files)
                enabled = len(base.targets(seq,j))>1
                current,odom,plans,_ = prior.infer(model,row,previous,j,enabled)
                if enabled:
                    data,counts = capture(model,row,current,previous,odom,plans)
                    path = archive/f'{i}.npz'
                    np.savez_compressed(path,**data)
                    digest = stats.digest(path)
                    rows.extend((scene,i,*rec,digest) for rec in counts)
                    del data
                previous = current
                del plans,row
                if (j+1)%8==0:
                    base.release_memory()
                if (j+1)%10==0:
                    print('capture',seed,scene,j+1,round(monotonic()-tic,1),round(base.memory_mib(),1),flush=True)
    if len(rows)!=276 or len(set(r[1] for r in rows))!=138:
        raise ValueError('Missing anchors')
    folder.mkdir(parents=True)
    path = folder/'actions.csv'
    stats.write(path,('scene','anchor','step','touched','outgoing','incoming','overlap',
                'both_voxel','debit','arrival','archive'),rows)
    info = dict(seed=seed,checkpoint=meta['sha256'],inputs=inputs,outputs={path.name:stats.digest(path)},
        anchors=len(rows)//2,windows=len(rows),seconds=monotonic()-tic,threads=torch.get_num_threads(),
        peak_mib=base.memory_mib())
    (folder/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('ready',seed,len(rows),round(info['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v198/movement'))
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v198_movement'))
    cli.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    old.truth.m.initialize(0)
    torch.set_num_interop_threads(1)
    for seed in opt.seeds:
        run(opt.root,opt.cache,seed)
