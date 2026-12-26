"""Resolve v130 source drift using raw, read-only git objects.

Never import or execute past versions. Compare each recorded file with a
known snapshot, then describe the narrower differences at function scope.
"""
from argparse import ArgumentParser
import ast
from collections import Counter
from hashlib import sha256
from pathlib import Path
import csv
import json
import subprocess


EVAL = 'tools/eval/eval_real_nuscenes_v7.py'
PATH = 'tools/eval/forecast_paths.py'
LIFT = 'projects/mmdet3d_plugin/models/model_utils/priorocc_v7.py'
PRE_BEAM = '8cead72feb5477410b9ced814c583b5630e35fe5'
BEAM = 'acd26d7e4418aa9a63f18844ac6567fb5d65ebe2'
MEMBER = '5642e627c534e1d052d78699b9b89103520fe531'
PRE_OBSERVER = '1b3d66bfc226f0646d6da9e938c447e6a1d2e3d8'
OBSERVER = 'a6ed32022827f58dfdee78630351e14c0f62a9a7'
REVISIONS = {EVAL: (PRE_BEAM, BEAM, MEMBER), PATH: (PRE_OBSERVER, OBSERVER),
             LIFT: (PRE_BEAM, BEAM)}


def functions(source):
    table = {}
    for item in ast.parse(source).body:
        if isinstance(item, ast.FunctionDef):
            table[item.name] = item
        elif isinstance(item, ast.ClassDef):
            for method in item.body:
                if isinstance(method, ast.FunctionDef):
                    table[item.name+'.'+method.name] = method
    return table


def diff(old, new):
    if set(old) != set(new):
        raise ValueError('Unexpected functions')
    return sorted(key for key in old if ast.dump(old[key]) != ast.dump(new[key]))


def beam_call_only(old, new):
    """The new beam argument is guarded and defaults to None for v109."""
    guards = []
    for node in ast.walk(new):
        if isinstance(node, ast.Call):
            for kw in list(node.keywords):
                if kw.arg == 'beam':
                    val = kw.value
                    if isinstance(val, ast.IfExp) and ast.unparse(val.orelse) == 'None':
                        guards.append(ast.unparse(val.test))
                        node.keywords.remove(kw)
    return guards == ['self.variant in BEAM_STUDENTS'] and ast.dump(old) == ast.dump(new)


def moved_only(old, new):
    """The unchanged statements can move; this does not prove bitwise equality."""
    if not (new.args.args[-1].arg == 'beam' and ast.unparse(new.args.defaults[-1]) == 'None'):
        return False
    new.args.args.pop()
    new.args.defaults.pop()
    body = [n for n in new.body if not (isinstance(n, ast.If) and
                                        ast.unparse(n.test) == 'beam is not None')]
    return (len(body)+1 == len(new.body) and ast.dump(old.args) == ast.dump(new.args) and
            Counter(map(ast.dump, old.body)) == Counter(map(ast.dump, body)))


def audit(path, rev, old, new):
    a, b = functions(old), functions(new)
    changes = diff(a, b)
    expected = []
    if path == EVAL and rev == PRE_BEAM:
        k = 'RealV7BenchModel.forward_frame'
        expected = [k, 'run']
        if not beam_call_only(a[k], b[k]):
            raise ValueError('Unexpected camera path')
    elif path == LIFT and rev == PRE_BEAM:
        k = 'lift_compact_v7'
        expected = [k]
        if not moved_only(a[k], b[k]):
            raise ValueError('Unexpected lifting change')
    elif path == PATH and rev == PRE_OBSERVER:
        expected = ['score']
    if expected != changes:
        raise ValueError('Unexpected differences')
    return '|'.join(changes)


def run(out):
    result = []
    for filename, revisions in REVISIONS.items():
        variants = {rev: subprocess.check_output(['git', 'show', rev+':'+filename]) for rev in revisions}
        latest = variants[revisions[-1]]
        for rev, data in variants.items():
            digest = sha256(data).hexdigest()
            ids = []
            for fold in 'ABC':
                for seed in range(2):
                    root = Path(f'experiment_reports/v130_spatial_{fold}_{seed}')
                    hashes = json.loads((root/'protocol.json').read_text())['hashes']
                    recorded, = [h for path, h in hashes.items() if Path(path).name == Path(filename).name]
                    if recorded == digest:
                        ids.append(fold+str(seed))
            result.append(dict(path=filename, revision=rev, sha256=digest, folds='|'.join(ids),
                               reference=revisions[-1], changed_functions=audit(filename, rev, data, latest)))
        matched = [i for r in result if r['path'] == filename for i in r['folds'].split('|')]
        if sorted(matched) != ['A0', 'A1', 'B0', 'B1', 'C0', 'C1']:
            raise ValueError('Unknown revision or duplicate')
    out.mkdir(parents=True, exist_ok=False)
    with (out/'versions.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, list(result[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    print('Found all 18 recorded hashes for the three files with version drift.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v154_versions'))
    run(parser.parse_args().out)
