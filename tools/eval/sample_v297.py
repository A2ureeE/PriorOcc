"""Compile observed transport into a sparse differentiable training sample.

The full trajectory plan is independent of visible sites. Only training
supervision is subsampled after both complete plans have been constructed.
"""
import numpy as np
import torch
from tools.eval import allocation_v285 as transfer, credit_v297 as law


def gather(labels,maps,plans,rng,limit):
    ids = labels.visible.numpy().astype('i8')
    when,site = ids//640000,ids%640000
    column = maps[when,:2,site//16]
    pair = []
    for k,plan in enumerate(plans):
        time = when-(1-k)
        pos = column[:,k]
        lookup = plan.routes.lookup.numpy()
        rows = lookup[time.clip(min=0),pos.clip(min=0)]
        pair.append(np.where((time>=0)&(pos>=0),rows,-1))
    updates = np.stack(pair,1)
    visible = np.flatnonzero((updates>=0).any(1))
    if len(visible)>limit:
        visible = np.sort(rng.choice(visible,limit,replace=False))
    y = labels.truth[visible].astype('i8')//18
    np.testing.assert_array_equal(when[visible],y//18)
    return when[visible],site[visible],column[visible],updates[visible],y%18


def incidence(routes,row):
    """Return the source to remove and every incoming edge for each query."""
    entries = len(routes.sites)
    edges,exits = routes.dest.numpy(),routes.exits.numpy()
    leave = np.full(entries+1,-1,np.int64)
    leave[exits] = np.arange(exits.shape[1])
    degree = np.bincount(edges,minlength=entries+1)
    counts = degree[row]
    index = np.repeat(np.arange(len(row)),counts)
    edge_start = degree.cumsum()-degree
    site_start = counts.cumsum()-counts
    which = edge_start[row[index]]+np.arange(len(index))-site_start[index]
    order = np.argsort(edges,kind='stable')[which]
    return leave[row],routes.row.numpy()[order],index,routes.value.numpy()[order]


def tensor(x,p):
    return torch.as_tensor(x,device=p.device)


def read(volume,v):
    at = tensor(v,volume)
    return volume.view(-1,18)[at.clamp_min(0)]*(at>=0)[...,None]


def compile_batch(sel,plans,features,volumes):
    when,v,columns,updates,y = sel
    source,dest,values,leave,merged = [],[],[],[],[]
    offset = 0
    for i,(plan,vol) in enumerate(zip(plans,volumes)):
        route = plan.routes
        origin,src,query,amount = incidence(route,updates[:,i])
        leave.append(np.where(origin>=0,origin+offset,-1))
        source.append(src+offset)
        dest.append(query*2+i)
        donor = route.source.numpy()[src]
        p = law.normalize(read(vol,donor*16+v[query]%16).float())
        values.append(p[:,law.MOBILE]*tensor(amount,vol)[:,None])
        merged.append(read(vol,columns[:,i]*16+v%16))
        offset += len(route.source)
    merged += [read(vol,v) for vol in volumes]
    device = volumes[0]
    return law.Batch(tensor(when,device),tensor(y,device),torch.stack(merged,1),
                     tensor(np.stack(leave,1),device),tensor(np.concatenate(source),device),
                     tensor(np.concatenate(dest),device),torch.cat(values),
                     tensor(torch.cat([z.fraction for z in plans]),device),
                     tensor(np.concatenate(features),device))


def glue(items):
    if not items:
        raise ValueError('No evidence')
    arrays = [[] for _ in law.Batch._fields]
    q = n = 0
    for data in items:
        changed = data._replace(leave=torch.where(data.leave>=0,data.leave+n,-1),
                                source=data.source+n,dest=data.dest+q*2)
        for parts,field in zip(arrays,changed):
            parts.append(field)
        q += len(data.time)
        n += len(data.r)
    return law.Batch(*(torch.cat(k,0) for k in arrays))


def verify(batch,sel,plans,volumes,config,route,maps):
    when,v,_,rows,_ = sel
    device = volumes[0]
    sparse = [transfer.transfer(vol,plan.to(vol.device)) for vol,plan in zip(volumes,plans)]
    zero = law.probabilities(batch.r,batch.x,batch.r.new_zeros(batch.x.shape[1]))
    torch.testing.assert_close(zero,batch.r)
    new = law.move(batch,zero)
    full = law.normalize(batch.votes.float())
    for j,out in enumerate(sparse):
        valid = rows[:,j]>=0
        full[tensor(valid,device),j] = out.field[tensor(rows[valid,j],device),tensor(v[valid]%16,device)].float()
    err = (full-new).abs().max().item()
    if err>.00051 or new.min()<-1.e-6:
        raise ValueError('Incorrect observations')
    sums = new.sum(-1)
    torch.testing.assert_close(sums,(batch.votes.float().sum(-1)>0).float(),atol=2.e-6,rtol=1.e-6)
    hard = route.predict(volumes[1],volumes[0],maps,config,*sparse)
    truth = hard.view(-1)[tensor(when*640000+v,device)]
    p = law.decide(*law.scores(full,batch.time,config))
    raw = law.decide(*law.scores(new,batch.time,config))
    count = [int((pred!=truth).sum()) for pred in (p,raw)]
    if count[0]>1 or count[1]>max(2,len(v)*.001):
        raise ValueError('Packed final decisions do not reproduce the dense output')
    return dict(maximum=err,sites=len(v),joint=count[0],unrounded=count[1])
