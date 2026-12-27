"""How much speed history is warranted by observed footprint and previous errors?"""
import numpy as np
from tools.eval import lifetime_v320 as base

MODES = ('refit','linear','narrow','tensor','area','distance','reverse','delayed','prior')
CELL = base.fast.pair.CELL
FLOOR = CELL**2/12.


def resolution(shape, effective_inverse, direct, linear, dt):
    if (shape.shape!=(len(direct),2,2) or direct.shape!=linear.shape or direct.shape[1:]!=(2,)
            or effective_inverse.shape!=(len(direct),) or not .1<dt<2.):
        raise ValueError('Incompatible actor positions')
    delta = linear-direct
    narrow = (FLOOR/np.linalg.eigvalsh(shape)[:,0].clip(min=FLOOR)).clip(0.,1.)
    axis = np.linalg.solve(shape,delta[...,None])[...,0]*FLOOR
    extent = CELL**2/(CELL**2+(direct**2).sum(1)*dt**2)
    speeds = dict(refit=direct,linear=linear,narrow=direct+delta*narrow[:,None],
                  tensor=direct+axis,area=direct+delta*effective_inverse[:,None],
                  distance=direct+delta*extent[:,None],reverse=linear-delta*narrow[:,None])
    return speeds,narrow


class Ledger:
    """Only forecasts issued before the current observation are scored."""
    def __init__(self,n):
        self.valid = np.zeros((n,4),dtype=bool)
        self.residual = np.zeros((n,4,2,2))
        self.velocity = np.zeros_like(self.residual)
        self.statistics = np.zeros((n,3))

    def update(self,idx,rotation,observed,gap,direct,linear,active):
        if (idx.ndim!=1 or idx.min(initial=-1)<-1 or idx.max(initial=-1)>=len(self.valid)
                or observed.shape!=(len(idx),2) or direct.shape!=linear.shape
                or direct.shape!=observed.shape or rotation.shape!=(2,2)
                or active.shape!=idx.shape or not .1<gap<2.):
            raise ValueError('Invalid velocity ledger input')

        def aligned(value):
            fill = np.zeros((1,*value.shape[1:]),dtype=value.dtype)
            return np.concatenate((value,fill))[idx]

        carried = aligned(self.valid)
        velocity = aligned(self.velocity) @ rotation.T
        residual = aligned(self.residual) @ rotation.T + gap*(velocity-observed[:,None,None,:])
        previous = residual[:,:,0,:]
        difference = residual[:,:,1,:]-previous
        improvement = -(previous*difference).sum(2)
        separation = (difference**2).sum(2)
        now = Ledger(len(idx))
        now.statistics = aligned(self.statistics)+np.stack([(improvement*carried).sum(1),
                              (separation*carried).sum(1),carried.sum(1)],1)
        now.valid[:,1:] = carried[:,:-1]
        now.valid[:,0] = active
        now.velocity[:,1:] = velocity[:,:-1]
        now.velocity[:,0] = np.stack((direct,linear),1)
        now.residual[:,1:] = residual[:,:-1]
        return now

    def estimate(self,prior):
        gain,scale,count = self.statistics.T
        # Quantization variance of the observed centroid on both axes.
        floor = 2.*FLOOR*count.clip(min=1.)
        return ((gain+floor*prior)/(scale+floor)).clip(0.,1.)


class History(base.History):
    def __init__(self):
        super().__init__()
        self.ledger = None

    def step(self,packet,prev2cur,gaps):
        record = super().step(packet,prev2cur,gaps)
        if record is None:
            self.ledger = Ledger(len(self.prior.size))
            return None
        actors = self.prior
        effective = np.bincount(actors.elements,weights=actors.share**2,minlength=len(actors.size))
        direct,linear = record.choices['refit'],record.choices['linear']
        choices,weight = resolution(actors.shape,effective,direct,linear,record.gap)
        u,idx = self.edge
        valid = np.zeros(len(idx),dtype=bool)
        valid[record.a] = True
        self.ledger = self.ledger.update(idx,record.rotation,u,record.gap,direct,linear,valid)
        for name,prior in (('delayed',0.),('prior',weight)):
            mix = self.ledger.estimate(prior)
            choices[name] = direct+(linear-direct)*mix[:,None]
        if tuple(choices)!=MODES or not all(np.isfinite(v).all() for v in choices.values()):
            raise ValueError('Non-finite velocity')
        return record._replace(choices=choices)
