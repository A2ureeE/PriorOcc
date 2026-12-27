"""Preserve native 19-way teacher probabilities, test equally wide controls.

All methods share the initial v192 coarse context, except the fully student
control. Conditional replacements leave each cell's nine group totals intact.
"""
import numpy as np

from tools.eval import context_v192 as ctx


f = ctx.f
GROUPS = (*f.CITY, tuple(sorted(set(range(19)).difference(*f.CITY))))
CHANGES = ('row_members', 'near_members', 'shift_members')
COMPARE = [('reference', 'student'), ('reference', 'aligned'), ('pure', 'student'),
           ('pure', 'aligned'), ('student', 'row'), ('row', 'near'), ('near', 'aligned'),
           ('student', 'aligned'), ('student', 'local'), ('half_row', 'aligned'),
           ('neighbor', 'aligned'), ('row_members', 'aligned'), ('near_members', 'aligned'),
           ('shift_members', 'aligned'), ('student', 'row_members')]


def relocated(p, mode):
    """Fixed 22-cell row shift or neighbor pair swap, no camera wrap."""
    if mode not in ('neighbor', 'half_row') or len(p) % 4224:
        raise ValueError('Need full cameras')
    grid = p.reshape(-1, 44, p.shape[1])
    idx = np.arange(44)
    col = (idx ^ 1) if mode == 'neighbor' else (idx+22) % 44
    return grid[:, col].reshape(p.shape)


def redistribute(mass, source, row):
    """Keep original group totals. Replace only relative member frequencies.

    A group with no mass at the donor cell falls back to the row frequencies.
    The target itself belongs to that row, so an entirely unsupported row can
    only occur for a zero target group.
    """
    if mass.shape != source.shape or source.shape != row.shape or mass.shape[1] != 19:
        raise ValueError('Need ordered Cityscapes probabilities')
    out = mass.copy()
    for members in GROUPS:
        if len(members) == 1:
            continue
        donor = source[:, members].astype(np.float64)
        missing = donor.sum(1) == 0
        donor[missing] = row[missing][:, members]
        total = donor.sum(1, keepdims=True)
        current = mass[:, members].sum(1, keepdims=True, dtype=np.float64)
        if np.any((total == 0) & (current > 0)):
            raise ValueError('Row must contain its own target group')
        out[:, members] = current*donor/np.where(total > 0, total, 1.)
    before, after = [f.groups(q, f.CITY, True) for q in (mass, out)]
    if not np.allclose(before, after, atol=3.e-7, rtol=0.) or not np.isfinite(out).all():
        raise ValueError('Coarse class totals changed')
    return out


def own19(p):
    """The student's full 17 classes plus top-two gap and normalized entropy."""
    _, gap, entropy = f.confidence(p)
    return np.column_stack((p, gap, entropy))


def design(x, soft):
    """Reproduce both v192 endpoints exactly, sharing identical columns."""
    base, old = ctx.design(x, soft)
    keep = np.unique(np.concatenate([old[k] for k in ('student', 'aligned', 'fine')]))
    data = [base[:, keep]]
    offset = len(keep)
    def add(v):
        nonlocal offset
        if not np.isfinite(v).all() or v.shape != (len(base), 19):
            raise ValueError('Unexpected additional input block')
        data.append(v.astype(np.float32, copy=False))
        offset += v.shape[1]
        return np.arange(offset-v.shape[1], offset)
    student = np.searchsorted(keep, old['student'])
    coarse = np.searchsorted(keep, old['aligned'])
    fine = np.searchsorted(keep, old['fine'])
    if not np.array_equal(fine[:len(coarse)], coarse) or len(fine) != 435:
        raise ValueError('Unexpected v192 layout')
    row, near, local = fine[-57:].reshape(3, 19)
    raw = base[:, old['fine'][-19:]]
    whole = base[:, old['fine'][-57:-38]]
    q = np.where(x['candidate'][:, :1] >= 0, x['average'], x['anchor'])
    background, _, neighbors = ctx.surroundings(q)
    a, b, c = (add(own19(v)) for v in (background, neighbors, q))
    settings = dict(reference=coarse, pure=np.r_[student, a, b, c],
                    student=np.r_[coarse, a, b, c], row=np.r_[coarse, row, b, c],
                    near=np.r_[coarse, row, near, c], aligned=fine,
                    local=np.r_[coarse, a, b, local])
    sources = dict(row_members=whole)
    for key, alternative in (('neighbor', 'near_members'), ('half_row', 'shift_members')):
        moved = relocated(raw, key)
        settings[key] = np.r_[coarse, row, near, add(moved)]
        sources[alternative] = moved
    moved = {}
    for key, donor in sources.items():
        proposal = redistribute(raw, donor, whole)
        across, _, adjacent = ctx.surroundings(proposal)
        settings[key] = np.r_[coarse, add(across), add(adjacent), add(proposal)]
        moved[key] = .5*np.abs(proposal-raw).sum(1)
    matrix = np.column_stack(data).astype(np.float32, copy=False)
    if (not np.array_equal(matrix[:, fine], base[:, old['fine']])
            or any(len(set(v)) != len(v) for v in settings.values())
            or {len(v) for k, v in settings.items() if k != 'reference'} != {435}):
        raise ValueError('Unequal readout widths')
    return matrix, settings, moved
