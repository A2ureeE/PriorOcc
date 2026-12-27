"""Each class has one evidence budget per parent voxel, independent of its recipients."""
import torch
from tools.eval import layout_v324 as layout, trace_v245 as trace

MODES = ('wrong','occupied','group','classwise','reverse','wrong_classwise','fade','balance')


def scale(values):
    total = values.mean(1,keepdim=True)
    # Do not shrink the parent budget when all eight competing likelihoods are tiny.
    active = total>=1.e-20
    divisor = torch.where(active,total,torch.ones_like(total))
    return torch.where(active,values/divisor,torch.ones_like(values))


def allocate(amount,prior,mode):
    """amount is the squared, bounded prior, in units of the parent evidence denominator."""
    if (amount.shape!=(len(prior),17) or prior.shape[1:]!=(8,18)
            or mode not in ('occupied','group','classwise','reverse','fade','balance')):
        raise ValueError('Need 8 native distributions and 17 parent class masses')
    spatial = prior[:,:,:17].float()
    mass = amount.float()[:,None,:]
    if mode=='occupied':
        interest = spatial.sum(2,keepdim=True)
    elif mode=='group':
        group = prior.new_tensor(trace.GROUP[:17],dtype=torch.long)
        role = torch.nn.functional.one_hot(group,3).float()
        interest = (spatial@role).index_select(2,group)
    elif mode=='reverse':
        interest = spatial.flip(1)
    else:
        interest = spatial
    if mode=='fade':
        high = interest.amax(1,keepdim=True)
        return mass*torch.where(high>0,interest/high.clamp_min(1.e-20),torch.ones_like(interest))
    if mode=='balance':
        want = scale(spatial.sum(2,keepdim=True))*mass.sum(2,keepdim=True)
        # Preserve all column totals exactly at each iteration. Rows approach the occupancy budgets.
        value = mass*scale(spatial.clamp_min(1.e-15))
        for _ in range(6):
            value = mass*scale(value*(want/value.sum(2,keepdim=True).clamp_min(1.e-20)))
        return value
    return mass*scale(interest)


def evidence(q,prior,mode,check=False):
    amount = q.float().square()
    value = allocate(amount,prior,mode)
    if check:
        if (value<0.).any() or not value.isfinite().all():
            raise ValueError('Nonphysical allocation')
        if mode!='fade':
            torch.testing.assert_close(value.mean(1),amount,rtol=1.e-5,atol=1.e-6)
    if mode!='fade':
        uncommitted = (1.-amount.sum(1)).clamp_min(1.e-7)
        value = value/(uncommitted[:,None,None]+value.sum(2,keepdim=True))
    return value.sqrt().half()


def distribute(raw,tag,cue,check):
    active = torch.nonzero(cue[:,17]>0.,as_tuple=True)[0]
    index = layout.children(active)
    spatial = raw.view(-1,18)[index].float().softmax(-1)
    source = cue[active,:17]
    for arm in tag:
        hint = evidence(source,spatial,arm.removeprefix('wrong_'),check)
        result = cue.new_zeros(640000,20)
        result[index.reshape(-1),:17] = hint.reshape(-1,17)
        yield arm,result,1


def variants(raw,cue,wrong,step):
    yield 'refit',cue,2
    yield 'wrong',wrong,2
    yield from distribute(raw,[k for k in MODES if not k.startswith('wrong')],cue,step.cold)
    yield from distribute(raw,['wrong_classwise'],wrong,step.cold)
