"""Disaggregate a geometric cell's pre-lift semantic evidence over its voxels.

The image tells us which labels should be present. The uncorrected spatial
prediction supplies the local shape. Reconcile them without cloning a
single class cue into all eight positions of an object boundary.
"""
import torch

METHODS = ('repeat','occupied','classwise','transport','opposite','flip','height','uniform','shift')


def group(x):
    """XYZC -> coarse XYZ by child XYZ, no permutation between X and Y."""
    if x.ndim!=4 or any(n%2 for n in x.shape[:3]):
        raise ValueError('Expected even spatial dimensions')
    h,w,d,c = x.shape
    return (x.reshape(h//2,2,w//2,2,d//2,2,c).permute(0,2,4,1,3,5,6)
            .reshape(-1,8,c))


def volume(cells,shape):
    h,w,d = shape
    if cells.ndim!=3 or cells.shape[1]!=8 or any(n%2 for n in shape):
        raise ValueError('Expected eight children')
    return (cells.reshape(h//2,w//2,d//2,2,2,2,cells.size(-1)).permute(0,3,1,4,2,5,6)
            .reshape(h,w,d,-1))


def ratio(a,b):
    return a/torch.where(b>0.,b,torch.ones_like(b))


def allocate(semantic,mass,method='transport'):
    """semantic [cells,labels] is squared evidence, mass [cells,8,labels].

    The average outgoing evidence of each class is exactly its input.
    For transport, per-voxel totals are proportional to their original
    occupied probabilities. Keep the largest possible same-class mass
    before redistributing any class shortfall.
    """
    if (method not in METHODS or semantic.ndim!=2 or semantic.shape[1]<2
            or mass.shape!=(len(semantic),8,semantic.shape[1])
            or semantic.dtype!=mass.dtype or mass.device!=semantic.device):
        raise ValueError('Inconsistent cell evidence')
    source = semantic[:,None]
    copies = source.expand_as(mass)
    if method=='repeat':
        return copies
    if method=='uniform':
        source = source.mean(-1,keepdim=True).expand_as(source)
        copies = source.expand_as(mass)
    if method=='height':
        # Use the estimated vertical extent, but no within-cell horizontal offset.
        n,_,c = mass.shape
        mass = mass.reshape(n,4,2,c).mean(1,keepdim=True).expand(n,4,2,c).reshape(n,8,c)
    occupancy = mass.sum(-1,keepdim=True)
    average = occupancy.mean(1,keepdim=True)
    if method=='occupied':
        return torch.where(average>0.,source*ratio(occupancy,average),copies)
    if method=='classwise':
        h = mass.mean(1,keepdim=True)
        return torch.where(h>0.,source*ratio(mass,h),copies)
    total = source.sum(-1,keepdim=True)
    # Express each voxel's contribution in the same units as the original
    # image evidence. Its average has the target total but a different
    # composition until reconciliation.
    measure = ratio(mass,average)*total
    mixture = measure.mean(1,keepdim=True)
    preserve = ratio(torch.minimum(source,mixture),mixture)
    if method=='opposite':
        # The independent class conditional ignores shape within each type.
        # Preferentially deliver evidence to the least compatible children,
        # preserving the same occupied and class marginals as transport.
        avoid = (occupancy-mass).clamp_min(0.)
        measure = ratio(avoid,average)*(total/(mass.size(-1)-1))
        mixture = measure.mean(1,keepdim=True)
        preserve = ratio(torch.minimum(source,mixture),mixture)
    kept = measure*preserve
    loss = (measure-kept).sum(-1,keepdim=True)
    missing = (source-mixture).clamp_min(0.)
    scale = missing.sum(-1,keepdim=True)
    mixture = torch.where(scale>0.,ratio(missing,scale),ratio(source,total))
    assigned = torch.where(average>0.,kept+loss*mixture,copies)
    return assigned.flip(1) if method=='flip' else assigned


def render(plain,trace,method):
    """Map all current observations to the native XYZ grid before temporal use."""
    if plain.ndim!=4 or plain.shape[-1]!=18 or trace.shape!=(plain[...,0].numel()//8,20):
        raise ValueError('Unregistered current prior')
    data = trace.float()
    if method=='shift':
        h,w,d = plain.shape[:3]
        data = data.reshape(h//2,w//2,d//2,20).roll(w//4,1).reshape(-1,20)
    cells = group(plain[...,:17].float())
    mass = allocate(data[:,:17].square(),cells,method)
    hint = torch.cat([mass.clamp_min(0.).sqrt(),data[:,None,17:].expand(-1,8,3)],-1)
    return volume(hint.half(),plain.shape[:3])


def gather(current,previous,maps,ids):
    """Exactly match the four origins of the history readout, including invalid sites."""
    if (current.shape!=(200,200,16,20) or previous.shape!=current.shape
            or maps.shape!=(5,3,40000) or ids.ndim!=2 or ids.shape[0]!=5):
        raise ValueError('Inconsistent fine-scale origins')
    origin = maps[:,:2].gather(2,(ids//16)[:,None].expand(-1,2,-1)).long()
    a,b = (origin*16+(ids%16)[:,None]).unbind(1)
    def pull(value,site):
        return value.view(-1,20)[site.clamp_min(0)]*(site>=0)[...,None]
    return torch.stack((pull(current,a),pull(previous,b),pull(current,ids),pull(previous,ids)),2)
