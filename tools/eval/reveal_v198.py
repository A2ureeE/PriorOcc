"""Causal sparse readout for a latent surface under the v174 short action.

No labels, boxes, visibility masks or new velocity estimates are accepted.
"""
from typing import NamedTuple

import numpy as np

RULES = ('history','perimeter','consensus','reclass','layer')
LEVEL = np.arange(16,dtype=np.int16)[None,:]


def ground(label):
    return (label>=11)&(label<=14)


class Gate(NamedTuple):
    out: np.ndarray
    received: np.ndarray
    vacated: np.ndarray
    remains: np.ndarray
    eligible: np.ndarray
    exposure: np.ndarray
    semantic: np.ndarray
    layer: np.ndarray


def movement(still,short,debit,arrival):
    """All arrays use touched XY columns by height, including hidden cells."""
    if (still.ndim!=2 or still.shape[1]!=16 or
        any(x.shape!=still.shape for x in (short,debit,arrival)) or
        any(np.any((x<0)|(x>17)) for x in (still,short)) or
        any(not np.isfinite(x).all() or np.any(x<0) for x in (debit,arrival))):
        raise ValueError('Invalid movement observations')
    sent,paid = debit>0,arrival>0
    released = sent&(still==4)&(short==17)
    vacated = released.any(1)
    remains = (short==4).any(1)
    received = paid.any(1)
    eligible = vacated&~remains&~received
    ceiling = np.where(released,LEVEL,-1).max(1)
    region = (LEVEL<=ceiling[:,None])&eligible[:,None]
    surface = ground(short)
    free = (short==17)&~surface.any(1,keepdims=True)
    return Gate(sent.any(1),received,vacated,remains,eligible,region&free,
                region&surface,region&(short==17))


def choose(base,eligible,quality,cls):
    """One class change at most. np.argmax breaks ties at the lowest height."""
    pick = np.where(eligible,quality,-1.).argmax(1)
    selected = eligible&(LEVEL==pick[:,None])
    return np.where(selected,cls,base).astype(np.uint8)


def readout(still,short,debit,arrival,old,old_ground,ring):
    """Apply the registered rules to the same released motion, separately."""
    gate = movement(still,short,debit,arrival)
    expected = short.shape+(4,)
    if (old.shape!=short.shape or ring.shape!=expected or old_ground.shape!=expected or
        np.any((old>17)&(old!=255)) or np.any((old==255).any(1)!=(old==255).all(1)) or
        np.any(ring<0) or np.any(ring.sum(2)>16) or not np.isfinite(old_ground).all() or
        np.any((old_ground<0)|(old_ground>1))):
        raise ValueError('Invalid historical or neighbourhood evidence')
    historical = ground(old)&~(old==4).any(1,keepdims=True)
    count = ring.max(2)
    cls = (11+ring.argmax(2)).astype(np.uint8)
    geometry = count>=9
    same = historical&geometry&(old==cls)
    confidence = old_ground.max(2).astype(float)
    return gate,dict(history=choose(short,gate.exposure&historical,confidence,old),
        perimeter=choose(short,gate.exposure&geometry,count,cls),
        consensus=choose(short,gate.exposure&same,count,cls),
        reclass=choose(short,gate.semantic&same&(short!=cls),count,cls),
        layer=choose(short,gate.layer&same,count,cls))
