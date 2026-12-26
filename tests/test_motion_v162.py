import csv
from fractions import Fraction as F

import pytest

from tools.eval import motion_v162 as audit


def test_symmetric_exact_and_reverse():
    # Coverage changes .4 -> .5 and conditional correctness .5 -> .6.
    a = audit.rates((1, 10, 2, 4), (1, 5, 1, 3))
    b = audit.rates((1, 10, 3, 5), (1, 5, 1, 2))
    d = audit.difference(a, b)
    assert d['coverage_part'] == F(55, 1000)
    assert d['conditional_part'] == F(45, 1000)
    assert d['d_hit'] == F(1, 10)
    assert d['d_vacated'] == F(-1, 5)
    assert audit.joint(d) and audit.joint(d, quality=True)
    assert not audit.joint(d, no_growth=True)
    rev = audit.difference(b, a)
    assert all(v == -rev[k] for k, v in d.items())


def test_undefined_conditionals_stay_missing():
    a = audit.rates((1, 6, 0, 0), (0, 0, 0, 0))
    b = audit.rates((1, 6, 2, 3), (0, 0, 0, 0))
    d = audit.difference(a, b)
    assert d['d_hit'] == F(1, 3)
    assert d['d_vacated'] is None
    assert d['coverage_part'] is d['conditional_part'] is None
    assert not audit.joint(d)


def test_seed_mean_is_after_decomposition():
    a = audit.rates((1, 10, 2, 2), (1, 5, 1, 3))
    b = audit.rates((1, 10, 2, 8), (1, 5, 1, 3))
    mean = audit.average([a, b])
    assert mean['hit'] == F(1, 5)
    assert mean['hit'] != mean['coverage']*mean['conditional']
    avg = audit.average([audit.difference(a, b), audit.difference(b, a)])
    assert all(v == 0 for v in avg.values())


def test_only_conditional_improves_without_coverage_growth():
    a = audit.rates((1, 10, 2, 5), (1, 10, 3, 6))
    b = audit.rates((1, 10, 3, 4), (1, 10, 1, 4))
    d = audit.difference(a, b)
    assert d['coverage_part'] < 0 < d['conditional_part']
    assert audit.joint(d, no_growth=True)
    assert not audit.joint(audit.difference(a, a))


def test_inconsistent_input_count():
    with pytest.raises(ValueError):
        audit.rates((1, 4, 3, 1), (1, 2, 0, 2))


def test_scene_sum_and_support():
    scene = audit.SCENES[0]
    item = {(scene, k, c, part): (1, 3, 2, 2)
            for k in range(1, 5) for c in (4, 7) for part in audit.PARTS}
    item.update({('all', *key[1:]): value for key, value in item.items()})
    support = audit.validate(item)
    key = (scene, 4, 7, 'entered')
    item[key] = (1, 5, 2, 2)
    with pytest.raises(ValueError):
        audit.validate(item)
    item[('all', *key[1:])] = item[key]
    with pytest.raises(ValueError):
        audit.validate(item, support)


def test_only_missing_scenes_count_as_zero_when_pooling():
    scene = audit.SCENES[0]
    rec = {(scene, 4, 7, 'entered'): (1, 8, 2, 3)}
    assert audit.pool(rec, audit.SCENES, 4, 7, 'entered') == (1, 8, 2, 3)
    assert audit.pool(rec, audit.SCENES[1:], 4, 7, 'entered') == (0, 0, 0, 0)


def test_directed_pairs_and_followups():
    names = ['v146/open', 'v146/winner', 'v148/local', 'v148/ray', 'v148/shift',
             'v150/longer', 'v150/reflect', 'v156/cover', 'v160/protect']
    pairs = set(audit.pairs(names))
    assert ('v146/winner', 'v146/open') not in pairs
    assert all(('v146/open', model) in pairs for model in names[1:])
    assert all(('v146/winner', model) in pairs for model in names[2:])
    assert ('v150/longer', 'v150/reflect') in pairs
    assert ('v148/local', 'v160/protect') in pairs
    assert ('v148/shift', 'v148/ray') in pairs


def fixture_file(root, version, methods, seeds=(0, 1)):
    path = root/version
    path.mkdir()
    with (path/'motion.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['seed', 'method', 'scene', 'seconds', 'class', 'attribute',
                         'subset', 'boxes', 'voxels', 'same_class', 'nonfree'])
        for name in methods:
            for z in seeds:
                for scene in (*audit.SCENES, 'all'):
                    scale = len(audit.SCENES) if scene == 'all' else 1
                    for k in range(1, 5):
                        for c in (4, 7):
                            for part in audit.PARTS:
                                writer.writerow([z, name, scene, k/2, c, 'moving', part, scale,
                                                 6*scale, (1+z)*scale, 4*scale])


def test_optional_version_filter_and_missing_seed(tmp_path):
    fixture_file(tmp_path, 'v146', ['open', 'winner', 'other'])
    fixture_file(tmp_path, 'v156', ['cover'])
    fixture_file(tmp_path, 'v160', ['protect'], seeds=(0,))
    bank, sources, size = audit.load(tmp_path, ['v146:open,winner', 'v156'])
    assert list(bank) == ['v146/open', 'v146/winner', 'v156/cover']
    assert size == 80 and len(sources) == 2
    scores, deltas, robust, complete, missing = audit.summaries(bank)
    assert len(robust) == 3*4*2
    assert len(scores) == len(deltas) == complete == 3*4*2*9*3
    assert missing == 0
    assert all(r['joint_mean'] == 0 for r in robust)
    with pytest.raises(ValueError):
        audit.load(tmp_path, ['v146:open,winner', 'v160:protect'])


def test_seed_and_scene_means_remain_separate(tmp_path):
    fixture_file(tmp_path, 'v146', ['open', 'winner'])
    bank, _, _ = audit.load(tmp_path, ['v146'])
    # Here seed 0 improves at both endpoints but seed 1 is unchanged.
    first = bank['v146/winner'][0]
    for scene in audit.SCENES:
        first[scene, 4, 4, 'entered'] = (1, 6, 2, 3)
        first[scene, 4, 4, 'vacated'] = (1, 6, 1, 3)
    for part in audit.PARTS:
        first['all', 4, 4, part] = audit.pool(first, audit.SCENES, 4, 4, part)
    audit.validate(first, audit.validate(bank['v146/open'][0]))
    _, _, rows, _, _ = audit.summaries(bank)
    test = next(r for r in rows if r['class_id'] == 4 and r['seconds'] == 2)
    assert test['joint_mean'] and test['no_growth_loo']
    assert not test['joint_both'] and not test['no_growth_both']
