"""Read-only source provenance for the two SHA-256 fields recorded by v131."""
from argparse import ArgumentParser
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
STEPS = ('02cf6c62aab204b8d1e8cd543898bf9e861eec98',
         'acd26d7e4418aa9a63f18844ac6567fb5d65ebe2',
         'c61a7e3102094c58f0ac1d0986fe08a8c76ecfe9',
         'eeee54004368b1ab912318957630156e8a1f5204',
         '92e715b38438bc7779b7e8dc050c323868aaf304',
         'ec961e945fab5264820bf0161e5ce380375fc852')
FILES = {'training_code': 'tools/eval/train_camera_mini.py',
         'core_code': 'projects/mmdet3d_plugin/models/model_utils/priorocc_camera_core.py'}


def variants(raw):
    lf = raw.replace(b'\r\n', b'\n')
    values = (raw, lf, lf.replace(b'\n', b'\r\n'))
    return dict(zip(('raw', 'lf', 'crlf'), (hashlib.sha256(x).hexdigest() for x in values)))


def run(out):
    if os.environ['CUDA_VISIBLE_DEVICES'] != '-1':
        raise RuntimeError('Use CPU only')
    sys.path.insert(0, str(ROOT))
    from tools.eval import train_camera_mini as train
    paths = {'training_code': Path(train.__file__), 'core_code': Path(train.ar.core.__file__)}
    references = [json.loads(p.read_text()) for p in sorted((ROOT/'experiment_reports/v131').glob(
        '*/Real_*.json'))]
    if len(references) != 8:
        raise ValueError('Expected four modes and two seeds')
    rows = []
    matches = []
    for revision in (*STEPS, 'imported'):
        ok = True
        for key, path in FILES.items():
            expected, = {r[key] for r in references}
            actual = paths[key].resolve()
            if actual != ROOT/path:
                raise ValueError('Wrong module shadowing '+path)
            if revision == 'imported':
                raw = actual.read_bytes()
                if raw != (ROOT/path).read_bytes():
                    raise ValueError('Imported source differs from the working copy')
            else:
                raw = subprocess.check_output(['git', 'show', revision+':'+path], cwd=ROOT)
            info = variants(raw)
            match = info['raw'] == expected
            ok &= match
            rows.append(dict(revision=revision, field=key, path=path, nbytes=len(raw), **info,
                             match=match, imported_path=actual if revision == 'imported' else ''))
        if ok:
            matches.append(revision)
    if matches[:2] != list(STEPS[2:4]):
        raise ValueError('Could not reproduce recorded source hashes')
    out.mkdir(parents=True, exist_ok=False)
    with (out/'revisions.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Two matching snapshots', matches[:2])
    print('Current module paths', paths)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'experiment_reports/v144_revisions')
    run(parser.parse_args().out)
