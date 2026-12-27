"""Factor the gains of the inverse allocation into slot count and depth ownership."""
import torch
from tools.eval import quadrature_v232 as r

SCHEDULES = ('inverse','spread','equal')
CONTROLS = ('independent','reverse','matched_flat','matched_reverse','matched_near','matched_shift',
            'matched_mirror','matched_binary','matched_full','fixed','plain1','plain2','plain8','balanced8')
K = 8


def coarsen(p,a,z,keep,name):
    """All rays use their own probability distribution. No borrowed depth votes."""
    if name not in CONTROLS or p.shape!=keep.shape or p.size(1)!=88:
        raise ValueError('Unregistered allocation')
    if name.startswith('plain'):
        k = int(name.removeprefix('plain'))
        slots = torch.full((len(p),1),k,device=p.device,dtype=torch.long)
        return r.integrate(p*keep,slots,k),slots
    plan = r.o.assign(p,keep,a,z)
    if name=='balanced8':
        v = r.coarsen(plan,K,'balanced')
        return v.mass,v.slots
    if name in ('independent','reverse'):
        v = r.coarsen(r.o.assign(p,keep,a,z,name),K,'inverse')
        return v.mass,v.slots
    w = plan.mass
    m = plan.mobile.clamp_min(0.).minimum(w)
    slots = r.count_by_spread(m,w-m,K)
    slots = torch.where((slots>0)&(slots<K),K-slots,slots)
    if name=='matched_flat':
        mobile = w*plan.share
    elif name=='matched_reverse':
        mobile = r.o.assign(p,keep,a,z,'reverse').mobile
    elif name=='matched_near':
        # Same semantic class totals, zero learned depth order. Each
        # depth's preference is the rest of the measured ray CDF.
        mobile = r.o.assign(p,keep,1.-p.cumsum(1)+.5*p,z).mobile
    elif name=='matched_shift':
        if len(a)%704:
            raise ValueError('Each view needs one aligned feature raster')
        wrong = a.reshape(-1,16,44,88).roll(22,2).reshape_as(a)
        mobile = r.o.assign(p,keep,wrong,z).mobile
    elif name=='matched_mirror':
        # At all depths replace the mobile fraction by a class-independent
        # equal split. The schedule continues to come from the original plan.
        mobile = .5*w
    elif name=='matched_binary':
        # Preserve the budget but coarsen conditional evidence into two bins.
        mobile = r.o.assign(p,keep,(a>=.5).to(p.dtype),z).mobile
    elif name=='fixed':
        # Compare to a constant assignment favouring the mobile class.
        slots = torch.full_like(slots,6)
        mobile = m
    elif name=='matched_full':
        mobile = m
    else:
        raise ValueError('Missing treatment')
    mobile = mobile.clamp_min(0.).minimum(w)
    # Match the precomputed slot counts. A degenerate role cannot receive
    # weight under the original prior. Guard the prior-free mirror as well.
    mobile = torch.where(slots==0,0.,torch.where(slots==K,w,mobile))
    b = r.integrate(mobile,slots,K)+r.integrate(w-mobile,K-slots,K)
    return b,slots
