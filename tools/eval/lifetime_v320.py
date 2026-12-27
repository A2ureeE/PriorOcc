"""Online world velocity statistics using only observed correspondences."""
from typing import NamedTuple
import numpy as np

from tools.eval import compact_v293 as fast, halo_v305 as halo

MODES = ('refit', 'latest', 'chord', 'linear', 'decay', 'tangent', 'adaptive')


class Moments(NamedTuple):
    mass: np.ndarray
    time: np.ndarray
    center: np.ndarray
    tt: np.ndarray
    tx: np.ndarray

    @staticmethod
    def initial(n):
        return Moments(np.ones(n), np.zeros(n), np.zeros((n,2)), np.zeros(n), np.zeros((n,2)))

    def observe(self, idx, rotation, duration, delta, discount):
        def gather(w):
            return np.concatenate([w, np.zeros_like(w, shape=(1,*w.shape[1:]))])[idx]
        count = gather(self.mass)*discount
        mean_time = gather(self.time) - duration
        mean_xy = gather(self.center) @ rotation.T - delta
        ratio = count/(count+1.)
        tt = gather(self.tt)*discount + ratio*mean_time**2
        tx = (gather(self.tx) @ rotation.T)*discount[:,None] + (ratio*mean_time)[:,None]*mean_xy
        return Moments(count+1., ratio*mean_time, ratio[:, None]*mean_xy, tt, tx)

    def velocity(self):
        return self.tx/self.tt.clip(min=1.e-15)[:, None]


class Chain:
    """The fixed-size summaries are relative to the latest centroid and clock."""
    def __init__(self, n):
        self.long = Moments.initial(n)
        self.short = Moments.initial(n)
        self.displacement = np.zeros((n, 2))
        self.duration = np.zeros(n)
        self.guess = np.zeros((n, len(MODES)-1, 2))
        self.errors = np.zeros((n, len(MODES)-1))
        self.count = np.zeros(n)

    def update(self, u, idx, rotation, gap):
        n = len(u)
        if (u.shape != (n, 2) or idx.shape != (n,) or rotation.shape != (2,2)
                or np.any(idx < -1) or np.any(idx >= len(self.duration))
                or np.unique(idx[idx >= 0]).size != (idx >= 0).sum()
                or not 0.1 < gap < 2. or (u[idx < 0] != 0.).any()):
            raise ValueError('Missing or inconsistent alignment')

        def get(x):
            return np.concatenate([x, np.zeros((1, *x.shape[1:]))])[idx]

        candidates = get(self.guess) @ rotation.T
        v = get(self.guess[:, 1]) @ rotation.T
        d = u*gap
        r = (2*(u*v).sum(1) / ((u*u).sum(1)+(v*v).sum(1)).clip(min=1.e-16)).clip(0.,1.)
        tracked = idx >= 0
        seen = (get(self.duration) > 0.) & tracked
        new = Chain(n)
        new.long = self.long.observe(idx, rotation, gap, d, np.ones(n))
        new.short = self.short.observe(idx, rotation, gap, d, np.where(seen,r,1.))
        new.duration = get(self.duration) + gap*tracked
        new.displacement = (get(self.displacement) @ rotation.T) + d
        chord = new.displacement/new.duration.clip(min=1.e-15)[:, None]
        pair = np.where(seen[:,None], (u+v)*.5, u)
        tangent = u + .5*r[:,None]*(u-v)
        new.guess = np.stack((pair,u,chord,new.long.velocity(),new.short.velocity(),tangent), 1)
        # Only the proposals issued BEFORE this camera sample are scored.
        err = ((candidates*gap - d[:,None,:])**2).sum(2)
        new.errors = get(self.errors) + seen[:,None]*err
        new.count = get(self.count) + seen
        # Two independent square-grid centroid errors of width CELL, two axes.
        floor = fast.pair.CELL**2/3.
        precision = 1./(floor + new.errors/new.count.clip(min=1.)[:,None])
        adaptive = (new.guess*precision[:,:,None]).sum(1)/precision.sum(1)[:,None]
        all_velocities = dict(zip(MODES[:-1], new.guess.transpose(1,0,2)))
        all_velocities['adaptive'] = adaptive
        return new, all_velocities, r


class History:
    def __init__(self):
        self.prior = self.edge = self.chain = self.before = None

    def step(self, packet, prev2cur, gaps):
        if gaps[-1] == 0.:
            self.__init__()
        if (self.prior is None) != (gaps[-1]==0.) or (self.edge is None) != (gaps[0]==0.):
            raise ValueError('Nonchronological track input')
        parts = fast.regions(packet)
        if self.prior is None:
            self.prior, self.before, self.chain = parts, packet, Chain(len(parts.size))
            return None
        pose = fast.fc.planar(prev2cur[1])
        gap = float(gaps[1])
        edge = fast.pair.connect(fast.pair.edges(parts, self.prior, pose, gap))
        updated, choices, scores = self.chain.update(*edge, pose[:2,:2], gap)
        result = None
        if self.edge is not None:
            left, right = fast.sources(parts,self.prior,edge,self.edge,pose,gap)
            a = parts.owner.reshape(-1)[left.site]
            inverse = np.full(len(self.prior.size),-1)
            keep = scores > 0.
            inverse[edge[1][keep]] = np.flatnonzero(keep)
            b = inverse[self.prior.owner.reshape(-1)[right.site]]
            if (a<0).any() or (b<0).any():
                raise ValueError('Unmatched actor')
            if (not np.allclose(choices['refit'][a],left.velocity)
                    or not np.allclose(choices['refit'][b] @ pose[:2,:2],right.velocity)
                    or not np.allclose(scores[a],left.weight)):
                raise ValueError('Old kinematics were not reproduced')
            result = Proposal(left,right,a,b,choices,packet,self.before,pose[:2,:2],gap,updated.long.mass)
        self.prior, self.edge, self.chain, self.before = parts, edge, updated, packet
        return result


class Proposal(NamedTuple):
    left: object
    right: object
    a: np.ndarray
    b: np.ndarray
    choices: dict
    packet: np.ndarray
    previous: np.ndarray
    rotation: np.ndarray
    gap: float
    length: np.ndarray

    def align(self, learned):
        # Same active set, prior registration, continuation and halo in all arms.
        left = halo.continuation(self.left, self.gap, learned)
        for arm, speed in self.choices.items():
            a = left._replace(velocity=speed[self.a])
            b = self.right._replace(velocity=speed[self.b] @ self.rotation)
            yield arm, (halo.expand(a,self.packet), halo.expand(b,self.previous))
