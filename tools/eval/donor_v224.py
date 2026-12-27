"""Offline support for training-time roles. No recipient labels enter this module.

The cuboids, past and future poses and donor visible semantic voxels are
privileged supervision. No model or prediction is loaded.
"""
from dataclasses import dataclass

import numpy as np

SHAPE = (200, 200, 16)
SIZE = int(np.prod(SHAPE))
ORIGIN = np.array([-40., -40., -1.])
UNKNOWN = 255
EMPTY = 17
MOVABLE = (2, 3, 4, 5, 6, 7, 9, 10)
MODES = ('ego', 'clear', 'air', 'rigid', 'reverse', 'box', 'dual_ego', 'dual_rigid')


@dataclass
class Geometry:
    world: np.ndarray
    boxes: dict
    owner: np.ndarray
    cells: dict


def centres(indices):
    return ORIGIN+.4*(np.stack(np.unravel_index(indices, SHAPE), axis=1)+.5)


def transform(matrix, xyz):
    return xyz@matrix[:3, :3].T+matrix[:3, 3]


def address(matrix, xyz):
    p = np.floor((transform(matrix, xyz)-ORIGIN)/.4).astype(np.int32)
    valid = ((p >= 0) & (p < SHAPE)).all(1)
    slots = (p[:, 0]*200+p[:, 1])*16+p[:, 2]
    return slots, valid


def geometry(world, boxes):
    """Unique membership of physical voxel centres, independent of GT class."""
    if world.shape != (4, 4) or not np.isfinite(world).all():
        raise ValueError('Invalid ego pose')
    owner = np.full(SIZE, -1, np.int32)
    slots = {}
    for j, box in boxes.items():
        if j < 0 or box.category not in MOVABLE or np.any(box.half <= 0):
            raise ValueError('Invalid dynamic box id, category or dimensions')
        pose = np.linalg.inv(world)@box.pose
        centre = pose[:3, 3]
        radius = np.abs(pose[:3, :3])@box.half
        low = np.maximum(0, np.floor((centre-radius-ORIGIN)/.4).astype(int))
        high = np.minimum(SHAPE, np.floor((centre+radius-ORIGIN)/.4).astype(int)+1)
        if np.any(high <= low):
            continue
        ijk = np.indices(high-low, dtype=np.int32).reshape(3, -1).T+low
        local = (ORIGIN+.4*(ijk+.5)-centre)@pose[:3, :3]
        valid = (np.abs(local) <= box.half).all(1)
        active = np.ravel_multi_index(ijk[valid].T, SHAPE)
        owner[active] = np.where(owner[active] == -1, j, -2)
        slots[j] = active
    slots = {j: idx[owner[idx] == j] for j, idx in slots.items()}
    return Geometry(world, boxes, owner, slots)


def visible(labels, mask):
    if labels.shape != SHAPE or mask.shape != SHAPE or mask.dtype != np.bool_:
        raise ValueError('Invalid donor shape')
    return np.where(mask & (labels < 18), labels, UNKNOWN).astype(np.uint8).ravel()


def moved(target, source, source_label, xyz, reverse=False):
    """Map target world positions into a donor image of the same object."""
    result = np.full(SIZE, UNKNOWN, np.uint8)
    paired = np.zeros(SIZE, bool)
    for j in target.cells.keys() & source.boxes.keys():
        now, old = target.boxes[j], source.boxes[j]
        if now.category != old.category:
            raise ValueError('An instance changed its category')
        idx = target.cells[j]
        if not len(idx):
            continue
        motion = now.pose@np.linalg.inv(old.pose) if reverse else old.pose@np.linalg.inv(now.pose)
        slots, valid = address(np.linalg.inv(source.world)@motion@target.world, xyz[idx])
        paired[idx] = True
        result[idx[valid]] = source_label[slots[valid]]
    return result, paired


def lookup(target, source, labels, xyz, controls):
    """Undo ego motion, optionally accounting for rigid object motion.

    Clear only a visibly occupied movable object that was inside a unique
    donor box and has no box at the same location in the target geometry.
    No claim is made that a released site must be free: compare abstention
    with that explicit assumption.
    """
    if (labels.shape != (SIZE,) or labels.dtype != np.uint8
            or np.any((labels > EMPTY) & (labels != UNKNOWN)) or xyz.shape != (SIZE, 3)):
        raise ValueError('Expected one donor field and the full recipient lattice')
    address0, ok = address(np.linalg.inv(source.world)@target.world, xyz)
    ego = np.full(SIZE, UNKNOWN, np.uint8)
    ego[ok] = labels[address0[ok]]
    occupied = np.flatnonzero(np.isin(ego, MOVABLE) & (target.owner == -1))
    released = occupied[source.owner[address0[occupied]] >= 0]
    air = ego.copy()
    air[released] = EMPTY
    rigid, paired = moved(target, source, labels, xyz)
    rigid[~paired] = air[~paired]
    if not controls:
        return dict(ego=ego, rigid=rigid)
    clear = ego.copy()
    clear[released] = UNKNOWN
    wrong, same = moved(target, source, labels, xyz, reverse=True)
    if not np.array_equal(same, paired):
        raise ValueError('Unequal track support')
    wrong[~paired] = air[~paired]
    box = air.copy()
    for j in target.cells.keys() & source.boxes.keys():
        box[target.cells[j]] = source.boxes[j].category
    return dict(ego=ego, clear=clear, air=air, rigid=rigid, reverse=wrong, box=box)


def consensus(past, future):
    """Either contributor may abstain. Disagreement yields no label."""
    result = np.where(past == UNKNOWN, future, past)
    result[(past != UNKNOWN) & (future != UNKNOWN) & (past != future)] = UNKNOWN
    return result


def proposals(target, old, past_labels, new, future_labels, xyz):
    if old is target or new is target or old is new:
        raise ValueError('Three distinct frames required')
    result = lookup(target, old, past_labels, xyz, True)
    second = lookup(target, new, future_labels, xyz, False)
    for key in ('ego', 'rigid'):
        result['dual_'+key] = consensus(result[key], second[key])
    if tuple(result) != MODES:
        raise ValueError('Wrong control order')
    return result
