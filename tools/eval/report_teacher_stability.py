"""Descriptive paired checks, not independent replications of the four scenes.

Raw spatial learning curves and fixed_flux replay metrics are separate endpoints.
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import report_teacher_curve, run_v103_teacher as queue, run_v95

ROOT = Path('experiment_reports')


def paired(rows, cases, base):
    keys = {}
    for r in rows:
        if r['method']!='fixed_flux' or r['run'] not in cases:
            continue
        key = r['run'], int(r['seed']), r['scene']
        v = tuple(float(r[k]) for k in ('miou3d','miou4d'))
        if key in keys or not all(math.isfinite(x) and 0<=x<=100 for x in v):
            raise ValueError(f'Bad or duplicate endpoint {key}')
        keys[key] = v
    scenes = sorted({k for m,s,k in keys if m==base and k.startswith('scene-')})
    omissions = ['without/'+scene for scene in scenes]
    labels = ['all', *scenes, *omissions]
    if len(scenes)!=4 or set(keys)!={(m,s,k) for m in cases for s in (0,1) for k in labels}:
        raise ValueError('Expected full fold, individual scenes, omissions and both seeds')
    def improved(pair):
        return min(pair)>0
    result = []
    for model in cases:
        if model==base:
            continue
        d = {(s,k): tuple(x-y for x,y in zip(keys[model,s,k],keys[base,s,k]))
             for s in (0,1) for k in labels}
        avg = {k:tuple(mean(v) for v in zip(d[0,k],d[1,k])) for k in labels}
        entry = dict(run=model,baseline=base,
                     both_seeds_gain=int(all(improved(d[s,'all']) for s in (0,1))),
                     scenes_gain=sum(improved(avg[k]) for k in scenes),
                     omissions_gain=sum(improved(avg[k]) for k in omissions))
        for j,name in enumerate(('3d','4d')):
            entry['mean_'+name] = avg['all'][j]
            entry['seed0_'+name],entry['seed1_'+name] = d[0,'all'][j],d[1,'all'][j]
            entry['min_omit_'+name] = min(avg[k][j] for k in omissions)
            entry['max_omit_'+name] = max(avg[k][j] for k in omissions)
        result.append(entry)
    return result


def match_curve_runs(base,trial,digest):
    """v106 stored the cache digest under the old teacher_sha256 key."""
    for meta in (base,trial):
        if meta.get('teacher_cache_sha256',meta.get('teacher_sha256'))!=digest:
            raise ValueError('Different training teacher cache')
    if any(base[k]!=trial[k] for k in ('train','val')):
        raise ValueError('Different training or development samples')
    for key in ('fold','cache','epochs','first_seed','n_seeds','lr'):
        if base['args'][key]!=trial['args'][key]:
            raise ValueError('Different training settings: '+key)


def run(experiment, operation):
    if operation=='curve':
        if experiment not in ('v106','v109'):
            raise ValueError('Use the matched v106 probability cache only')
        models = tuple(run_v95.GROUPS[experiment])
        report = json.loads((ROOT/'v106_teacher_cache.json').read_text())
        meta = json.loads(Path('work_dirs/v106_geometry/run.json').read_text())
        source = json.loads((Path('work_dirs')/(experiment+'_geometry')/'run.json').read_text())
        match_curve_runs(meta,source,report['cache_sha256'])
        data = report_teacher_curve.read(ROOT/(experiment+'_curve.csv'),models)
        if experiment=='v109':
            baseline = tuple(run_v95.GROUPS['v106'])
            ref = report_teacher_curve.read(ROOT/'v106_curve.csv',baseline)
            data.update({k:v for k,v in ref.items() if k[0] in baseline[:2]})
            models = baseline[:2]+models
        tables = report_teacher_curve.summarize(data,report['seconds'],models)
        report_teacher_curve.write_tables(tables,ROOT/(experiment+'_curve_report'))
        return
    if experiment=='v103':
        cases = queue.CASES
    else:
        cases = {m[5:]:m for m in run_v95.GROUPS[experiment]}
    base = {'v103':'v103_early','v105':'v96_both','v106':'v106_plain','v109':'v106_binary',
            'v110':'v110_uniform','v111':'v96_both','v112':'v112_plain','v113':'v109_both',
            'v115':'v115_group','v117':'v109_both'}[experiment]
    if experiment=='v115':
        cases.update(v112_plain='Real_v112_plain',v109_both='Real_v109_both')
    if experiment in ('v113','v117'):
        cases.update(v106_plain='Real_v106_plain',v109_both='Real_v109_both',v109_shift='Real_v109_shift')
    if experiment=='v110':
        cases.update(v106_plain='Real_v106_plain',v106_edge='Real_v106_edge')
    if experiment=='v109':
        cases.update(v106_plain='Real_v106_plain',v106_binary='Real_v106_binary')
    aliases = {}
    if experiment in ('v105','v111'):
        cases[base]='Real_v96_both'
        aliases[base]='v105_control_end_rgb.json'
    folder = run_v95.report_path(experiment)
    if operation=='compare':
        queue.compare(folder/'paired.csv', cases,base,experiment,aliases)
        return
    rows = paired(queue.csv_rows(folder/'scene_seed.csv')+queue.csv_rows(folder/'leave_one_out.csv'),
                  cases,base)
    with (ROOT/(experiment+'_stability.csv')).open('x',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment',choices=('v103','v105','v106','v109','v110','v111','v112','v113','v115','v117'))
    parser.add_argument('operation',choices=('curve','compare','stability'))
    args = parser.parse_args()
    run(args.experiment,args.operation)
