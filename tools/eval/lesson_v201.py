"""Fixed-GT linear transfer of controlled teacher member probabilities."""
import numpy as np

from tools.eval import fine_v201 as fine, transfer_v192 as parent


ROLES = parent.ROLES
WIDTHS = (256, 512)
LESSONS = {key: ('student', key) for key in
           ('row', 'near', 'aligned', 'neighbor', 'half_row', 'local', *fine.CHANGES)}
LESSONS.update(total=('pure', 'aligned'), detail=('near', 'aligned'),
               members=('row_members', 'aligned'))
COMPARE = [('direct', k) for k in LESSONS]+[(k, 'aligned') for k in
           ('row', 'near', 'neighbor', 'half_row', *fine.CHANGES)]


def signals(pred):
    """Only the four training scenes supply regression targets to the student."""
    return {role: np.stack([pred[b][role]-pred[a][role] for a, b in LESSONS.values()], 1)
            for role in ROLES}


def original(x):
    return dict(labels=x['anchor'], site0=x['q'][:, 0], site1=x['q'][:, 1])


def add(bank, design, x, y, targets):
    """Unmodified true-label right-hand side plus independent residual terms."""
    tasks, _ = parent.assign.targets(x, y)
    anchor = original(x)
    for key in ROLES:
        _, use, truth = tasks[key]
        n = int(use.sum())
        features = np.column_stack((design[use], np.ones(n)))
        rhs = np.column_stack((truth[use]-anchor[key][use],
                               targets[key][use].reshape(n, 17*len(LESSONS))))
        if key not in bank:
            bank[key] = [features.T @ features, features.T @ rhs]
        else:
            bank[key][0] += features.T @ features
            bank[key][1] += features.T @ rhs


def solve(gram, rhs, width):
    """Same v192 ridge for the same training feature support."""
    n = gram[-1, -1]
    if (n <= 0 or gram.shape != (513, 513) or rhs.shape != (513, (1+len(LESSONS))*17)
            or width not in WIDTHS):
        raise ValueError('Missing or incompatible supervision')
    xm = gram[:width, -1]/n
    ym = rhs[-1]/n
    cov = gram[:width, :width]/n-np.outer(xm, xm)
    target = rhs[:width]/n-np.outer(xm, ym)
    ridge = parent.PENALTY*np.diag(cov)[:256].mean()
    if not np.isfinite(ridge) or ridge <= 0.:
        raise ValueError('Check original feature variance')
    beta = np.linalg.solve(cov+np.eye(width)*ridge, target)
    return parent.Solution(beta, ym-xm @ beta, ym[17:].reshape(-1, 17), int(n), float(ridge))


def deploy(design, x, models):
    """Predict without seeing any teacher, class or surface information."""
    preds, recovered = {'direct': {}}, {}
    for role, anchor in original(x).items():
        model = models[role]
        output = design[:, :len(model.beta)] @ model.beta+model.intercept
        delta = output.reshape(-1, len(LESSONS)+1, 17)
        baseline = anchor+delta[:, 0]
        project = parent.fit.project
        preds['direct'][role] = project(baseline)
        for j, name in enumerate(LESSONS):
            preds.setdefault(name, {})[role] = project(baseline+delta[:, j+1])
        recovered[role] = delta[:, 1:]
    return preds, recovered


def audit(store, predicted, reference, models, tasks, groups):
    """Estimate residual-to-zero, residual-to-training-mean and recovery errors."""
    for role in ROLES:
        use = tasks[role].take
        if not use.any():
            continue
        target = reference[role][use]
        error = ((target-predicted[role][use])**2).sum(2)
        base = (target**2).sum(2)
        fixed = ((target-models[role].training_mean)**2).sum(2)
        for group in ('all', 'mixed', 'single', 'dynamic', 'pedestrian', 'same_vehicle'):
            keep = groups[group][use]
            if not keep.any():
                continue
            values = np.column_stack((np.full(len(LESSONS), keep.sum()), base[keep].sum(0),
                                      fixed[keep].sum(0), error[keep].sum(0)))
            for j, name in enumerate(LESSONS):
                store[role, name, group] += values[j]
