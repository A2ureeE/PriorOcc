"""A single-frame, 18-number control for the contribution of class bias."""
import torch
from tools.eval import temporal_v211 as t


def calibrate(rows,seed,smoke=False):
    """No logit temperature, ego features, images from other frames or history."""
    if len(rows)!=(4 if smoke else 206):
        raise ValueError('Current samples only from every training anchor')
    x = torch.stack([v for v,_ in rows]).to('cuda',dtype=torch.float32)
    y = torch.stack([v for _,v in rows]).cuda()
    if x.shape!=(*y.shape,18) or y.shape!=(len(rows),t.train.SAMPLES):
        raise ValueError('One current logit vector per selected label')
    bias = torch.nn.Parameter(torch.zeros(18,device=x.device))
    opt = torch.optim.AdamW([bias],lr=.025,weight_decay=1.e-4,fused=True)
    groups = [t.train.batches(list(range(len(rows))),seed,i) for i in range(1 if smoke else 6)]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,groups)))
    losses = []
    for epoch in groups:
        scores = []
        for batch in epoch:
            ids = torch.tensor(batch,device=x.device)
            z = x.index_select(0,ids).view(-1,18)
            label = y.index_select(0,ids).flatten()
            opt.zero_grad(set_to_none=True)
            loss = t.fp.tr.objective((z+bias).softmax(-1),label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([bias],5.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            scores.append(loss.detach())
        losses.append(float(torch.stack(scores).mean()))
    return bias.detach(),dict(seed=seed,bias=bias.tolist(),losses=losses)


def gather(z,last,maps,samples):
    """Same registered locations for all arms. Return two different label banks."""
    if z.shape!=(200,200,16,18) or z.shape!=last.shape or maps.shape!=(5,3,40000):
        raise ValueError('Need aligned M1 or M2 frames')
    ids,y = samples
    ids = ids.to(z.device)
    votes = t.w.selected_votes(z[None],last[None],maps[None],ids[None])
    current = z.reshape(-1,18).index_select(0,ids[0])
    # The local path for the current frame always uses these probabilities.
    torch.testing.assert_close(current.float().softmax(-1),votes[0,:,2],rtol=1.e-5,atol=1.e-6)
    return (votes.half().cpu(),y),(current.float().cpu(),y[0].clone())


def static(raw,pose,bias=None):
    """Use every current site and extrapolate the class map with past odometry."""
    if raw.shape!=(200,200,16,18) or (bias is not None and bias.shape!=(18,)):
        raise ValueError('A dense volume and optionally one scalar per label')
    value = raw if bias is None else raw+bias
    return torch.as_tensor(t.static_labels(value,pose),device=raw.device,dtype=torch.uint8)
