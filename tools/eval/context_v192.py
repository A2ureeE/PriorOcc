"""Equal-width student and teacher context views for held-log diagnostics.

All rows are constructed before any class, depth or visibility labels enter.
The row excluding center and its horizontal neighbors never contains any of
the sites used for the near or local features.
"""
import numpy as np

from tools.eval import features_v184 as f


def surroundings(p):
    """Whole row, disjoint far row and four-neighbor means within camera."""
    if p.ndim != 2 or len(p) % 4224:
        raise ValueError('Expected complete, ordered camera groups')
    shape = p.shape
    grid = p.reshape(-1, 16, 44, shape[1])
    full = grid.sum(2, keepdims=True, dtype=np.float64)
    horizontal = np.zeros_like(grid, dtype=np.float64)
    horizontal[:, :, 1:] += grid[:, :, :-1]
    horizontal[:, :, :-1] += grid[:, :, 1:]
    n = np.full((1, 1, 44, 1), 2.)
    n[:, :, [0, 43]] = 1.
    far = (full-horizontal-grid)/(43.-n)
    near = horizontal
    near[:, 1:] += grid[:, :-1]
    near[:, :-1] += grid[:, 1:]
    m = np.full((1, 16, 1, 1), 2.)
    m[:, [0, 15]] = 1.
    near /= n+m
    return tuple(np.broadcast_to(z, grid.shape).reshape(shape).astype(np.float32)
                 for z in (full/44., far, near))


def descriptor(prob, q):
    """Same nine groups, confidence, spectrum and site agreement in every arm."""
    if prob.shape[1] != 9 or q.shape != (len(prob), 2, 8):
        raise ValueError('Unexpected group definitions')
    agreement = (prob[:, None, :8]*q).sum(2)
    return np.column_stack((prob, prob*prob, *f.confidence(prob), agreement))


def design(x, soft):
    student = f.student(x)
    soft = soft.astype(np.float32, copy=False)
    if (len(soft)*704 != len(student) or not np.isfinite(soft).all() or (soft < 0).any()
            or not np.allclose(soft.sum(1), 1., rtol=0., atol=.002)):
        raise ValueError('Invalid teacher data')
    rescaled = soft/soft.sum(1, keepdims=True)
    teacher = f.quadrants(rescaled, 'aligned').mean(1)
    avg = np.where(x['candidate'][:, :1] >= 0, x['average'], x['anchor'])
    q = f.groups(x['q'], f.NU)
    rows, indices = [], {}
    offset = 0
    def add(tag, values):
        nonlocal offset
        if tag in indices:
            raise ValueError('Repeated feature')
        rows.append(values)
        indices[tag] = np.arange(offset, offset+values.shape[1])
        offset += values.shape[1]
    add('raw', student)
    for name, source, table in (('own', x['anchor'], f.NU), ('avg', avg, f.NU),
                                ('teacher', teacher, f.CITY)):
        local = f.groups(source, table, True)
        if not np.allclose(local.sum(1), 1., atol=2.e-6, rtol=0.):
            raise ValueError('Invalid class distribution')
        entire, remote, adjacent = surroundings(local)
        for kind, arr in (('row', entire), ('far', remote), ('near', adjacent), ('here', local)):
            if kind == 'far' and name != 'teacher':
                continue
            add(name+'_'+kind, descriptor(arr, q))
    for shift in ('half_row', 'neighbor'):
        moved = f.quadrants(rescaled, shift).mean(1)
        add(shift, descriptor(f.groups(moved, f.CITY, True), q))
    # An explicitly separate extra-capacity analysis preserves the fine classes.
    row, _, near = surroundings(teacher)
    add('fine', np.column_stack((row, near, teacher)))
    base = np.concatenate([indices[k] for k in ('raw', 'own_row', 'own_near', 'own_here')])
    def replace(row='avg_row', near='avg_near', local='avg_here'):
        return np.concatenate((base, indices[row], indices[near], indices[local]))
    arms = dict(original=indices['raw'], own=base, student=replace(),
                row=replace('teacher_row'), far=replace('teacher_far'),
                near=replace('teacher_row', 'teacher_near'),
                aligned=replace('teacher_row', 'teacher_near', 'teacher_here'),
                neighbor=replace('teacher_row', 'teacher_near', 'neighbor'),
                half_row=replace('teacher_row', 'teacher_near', 'half_row'),
                local=replace(local='teacher_here'))
    widths = {len(cols) for name, cols in arms.items() if name not in ('original', 'own')}
    if len(widths) != 1:
        raise ValueError('Capacity mismatch')
    arms['fine'] = np.r_[arms['aligned'], indices['fine']]
    matrix = np.column_stack(rows).astype(np.float32, copy=False)
    if (matrix.shape[1] != offset or not np.isfinite(matrix).all()
            or any(len(set(v)) != len(v) for v in arms.values())):
        raise ValueError('Invalid predictors')
    return matrix, arms
