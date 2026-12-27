"""Offline sky exposure, counted on entire accepted lifts in the six train scenes."""
from collections import defaultdict

import numpy as np
from tools.eval import features_v184 as feat


FIELDS = tuple(name+'_'+kind for name in ('live', 'visible', 'occupied', 'dynamic')
               for kind in ('count', 'mass'))


def measures(data, seed):
    soft = data['sky']
    quadrants, hard = data['sky4'], data['sky_hard']
    if (soft.shape[-1] != 4224 or quadrants.shape != (*soft.shape, 4)
            or (soft < 0).any() or (soft > 1.).any() or (hard < 0).any() or (hard > 1.).any()
            or not np.allclose(soft, quadrants.mean(-1), rtol=0., atol=1.e-7)):
        raise ValueError('Unaligned sky probabilities')
    values = {k: data[k][:, seed] for k in FIELDS}
    for kind in ('count', 'mass'):
        arrays = [values[k+'_'+kind] for k in ('live', 'visible', 'occupied', 'dynamic')]
        if any(a.shape != soft.shape or not np.isfinite(a).all() or (a < 0).any() for a in arrays):
            raise ValueError('Missing or invalid data')
        if any((a < b).any() for a, b in zip(arrays, arrays[1:])):
            raise ValueError('Exposure subsets are not nested')
    valid = data['hc'] >= 0
    dynamic = np.isin(data['hc'], feat.DYNAMIC)
    fields = dict(cells=np.ones_like(soft, dtype=bool), retained=values['live_count'] > 0,
                  any_occ=values['occupied_count'] > 0, any_dynamic=values['dynamic_count'] > 0,
                  any_hit=valid.any(-1), any_dynamic_hit=dynamic.any(-1),
                  hits=valid.sum(-1), dynamic_hits=dynamic.sum(-1), **values)
    masks = dict(all=np.ones_like(soft, dtype=bool), mean50=soft >= .5, mean90=soft >= .9,
                 mean99=soft >= .99, min90=quadrants.min(-1) >= .9,
                 hard_all=hard == 1.)
    for name, mask in masks.items():
        yield name, {k: float(v[mask].sum(dtype=np.float64)) for k, v in fields.items()}


def rows(cache, scenes):
    bank = defaultdict(lambda: defaultdict(float))
    for scene in scenes:
        with np.load(cache/(scene+'.npz'), allow_pickle=False) as z:
            data = {k: z[k] for k in ('sky', 'sky4', 'sky_hard', 'hc', *FIELDS)}
        for seed in (0, 1):
            for rule, values in measures(data, seed):
                for subset in ('all', scene):
                    for k, value in values.items():
                        bank[subset, seed, rule][k] += value
    for (subset, seed, rule), row in bank.items():
        baseline = bank[subset, seed, 'all']
        share = {k+'_percent': 100.*v/baseline[k] if baseline[k] else None for k, v in row.items()}
        yield dict(scene=subset, seed=seed, rule=rule, **row, **share)
