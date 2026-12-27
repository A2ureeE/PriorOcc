"""Check the local FlashOcc encoder export and arithmetic compatibility of EMA counts.

The scene list cannot be reconstructed from an epoch/update pair. Scenarios here
are explicitly conditional on an effective batch, a counter offset and rounding.
"""
import argparse
import ast
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src


FAMILY = Path('projects/configs/flashocc')
FULL = Path('projects/configs/priorocc/priorocc-r50-holefill-full.py')
DOC = Path('doc/cmd.md')
HOOK = Path('projects/mmdet3d_plugin/core/hook/ema.py')
SPECS = ('flashocc-r50-M0.py', 'flashocc-r50-nogate.py', 'flashocc-r50-4d-stereo.py')


def settings(file):
    """Only read literal configuration values, without importing training code."""
    raw = file.read_text()
    keywords = {node.arg: ast.literal_eval(node.value) for node in ast.walk(ast.parse(raw))
                if isinstance(node, ast.keyword) and
                node.arg in ('init_updates', 'max_epochs', 'samples_per_gpu')}
    src.check(set(keywords) == {'init_updates', 'max_epochs', 'samples_per_gpu'},
              'Missing EMA settings')
    src.check('bevdetv2-nuscenes_infos_train.pkl' in raw, 'Unmatched training filename')
    return keywords


def scenario(steps, offset, epochs, batch, n):
    src.check(epochs > 0 and batch > 0 and n > 0 and steps > offset >= 0, 'Bad counter parameters')
    per_epoch, rest = divmod(steps-offset, epochs)
    return dict(batch=batch, offset=offset, epochs=epochs, fit_steps=steps-offset,
                steps_per_epoch=per_epoch, leftover_steps=rest,
                ceil_low=(per_epoch-1)*batch+1 if not rest else None,
                ceil_high=per_epoch*batch if not rest else None,
                candidate_n=n, ceil_prediction=offset+epochs*((n+batch-1)//batch),
                floor_prediction=offset+epochs*(n//batch))


def compare_export(state, path):
    """Map the image encoder, FPN and depth projection directly to source tensors."""
    aliases = {'stem.0': 'img_backbone.conv1', 'stem.1': 'img_backbone.bn1',
               'lat0': 'img_neck.lateral_convs.0.conv', 'lat1': 'img_neck.lateral_convs.1.conv',
               'fpn0': 'img_neck.fpn_convs.0.conv'}
    depth = {'depth_w': 'img_view_transformer.depth_net.weight',
             'depth_b': 'img_view_transformer.depth_net.bias'}
    matches = {}
    with np.load(path, allow_pickle=False) as payload:
        for key in payload.files:
            if key in depth:
                parent = depth[key]
            else:
                layer, leaf = key.rsplit('.', 1)
                parent = aliases.get(layer, 'img_backbone.'+layer)+'.'+leaf
            expected, observed = state[parent].numpy(), payload[key]
            src.check(parent not in matches and expected.dtype == observed.dtype and
                      np.array_equal(expected, observed), 'Unexpected tensor '+key)
            matches[parent] = key
    selected = {k for k in state if k.split('.')[0] in
                ('img_backbone', 'img_neck', 'img_view_transformer')}
    src.check(set(matches) == selected, 'Incomplete encoder state')
    return dict(Counter(name.split('.')[0] for name in matches))


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use a CPU process')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    g = src.read(src.ROOT/'v167_inventory'/'inventory.json')['pretrain']
    raw, export = src.RAW.parents[1]/g['source'], src.BASE/'student_backbone.npz'
    src.check(src.sha(raw) == g['sha256'] and src.sha(export) == g['export'], 'Changed pretraining inputs')
    obj = torch.load(raw, map_location='cpu', weights_only=True)
    state = obj['state_dict']
    matched = compare_export(state, export)
    common = {filename: settings(FAMILY/filename) for filename in SPECS}
    usual = common[SPECS[0]]
    src.check(all(cfg == usual for cfg in common.values()), 'Configuration family has changed')
    config = settings(FAMILY/'flashocc-r50.py')
    cmd = DOC.read_text()
    cards, = re.findall(r'projects/configs/flashocc/flashocc-r50\.py\s+(\d+)', cmd)
    full_n, = re.findall(r'全量训练帧：(\d+) 帧', FULL.read_text())
    n, batch = int(full_n), int(cards)*usual['samples_per_gpu']
    epochs, initial = usual['max_epochs'], usual['init_updates']
    updates = int(obj['updates'])
    src.check(epochs == int(obj['epoch'])+1, 'Candidate epoch convention differs')
    alternatives = [scenario(updates, initial, epochs, b, n) for b in (batch//2, batch, batch*2)]
    alternatives.append(scenario(updates, 0, epochs, batch, n))
    for size in [len(src.read(src.RAW/'v1.0-mini'/'sample.json')),
                 sum(int(r['frames']) for r in table(src.ROOT/'v167_inventory'/'splits.csv')
                     if r['fold'] != 'dev')]:
        alternatives.append(scenario(updates, initial, epochs, batch, size))
    counters = Counter(int(v) for k, v in state.items() if k.endswith('num_batches_tracked'))
    result = dict(checkpoint=g['sha256'], updates=updates, epoch=int(obj['epoch']),
                  zero_based_epoch_assumed=True, tensors_verified=matched,
                  depth_channels=int(state['img_view_transformer.depth_net.weight'].shape[0]),
                  residual_counters=dict(counters), reference_configs=common, current_config=config,
                  command_cards=int(cards), full_frame_annotation=n,
                  scenario_is_training_source_proof=False,
                  hash={str(p): src.sha(p) for p in (DOC, FULL, HOOK, FAMILY/'flashocc-r50.py',
                                                      *(FAMILY/k for k in SPECS))})
    out.mkdir(parents=True, exist_ok=False)
    (out/'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
    src.save(out/'scenarios.csv', alternatives)
    print(matched, alternatives[1])


def table(file):
    import csv
    with file.open() as handle:
        return list(csv.DictReader(handle))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=src.ROOT/'v167_sources')
    run(parser.parse_args().out)
