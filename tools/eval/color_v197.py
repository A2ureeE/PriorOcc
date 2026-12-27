"""Check FlashOCC preprocessing under the pinned MMCV environment."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import mmcv
from mmcv.image import photometric
import numpy as np
from PIL import Image, __version__ as PIL_VERSION


def probe(root, inventory):
    if mmcv.__version__ != '1.5.3':
        raise ValueError('Use the FlashOCC environment pinned by its installer')
    cv2.setNumThreads(1)
    with inventory.open() as file:
        first = {}
        for row in csv.DictReader(file):
            first.setdefault(row['scene'], row['token'])
    mean = np.array([123.675, 116.28, 103.53], np.float32)
    std = np.array([58.395, 57.12, 57.375], np.float32)
    rows = json.loads((root/'v1.0-mini/sample_data.json').read_text())
    total, digest, max_error = Counter(), sha256(), 0.
    for shot in rows:
        if (shot['sample_token'] not in first.values() or not shot['is_key_frame']
                or not shot['filename'].startswith('samples/CAM_')):
            continue
        with Image.open(root/shot['filename']) as im:
            if im.size != (1600, 900) or im.mode != 'RGB':
                raise ValueError('Expected 1600 by 900 RGB')
            resized = im.resize((704, 396))
            crop = np.array(resized.crop((0, 140, 704, 396)))
            digest.update(crop)
            total.update(jpeg=1, pixels=704*256,
                         changed_by_swapping=int((crop[..., 0] != crop[..., 2]).sum()),
                         default_vs_cubic=int((np.asarray(resized) != np.asarray(
                             im.resize((704, 396), Image.BICUBIC))).sum()))
            actual = photometric.imnormalize(crop, mean, std, True)
            max_error = max(max_error, float(np.abs(actual-(crop[..., ::-1]-mean)/std).max()))
    if len(first) != 6 or total['jpeg'] != 36 or max_error > 1.e-6:
        raise ValueError('Wrong input count or normalization')
    return dict(total, mmcv=mmcv.__version__, pillow=PIL_VERSION, cv2=cv2.__version__,
                max_error_vs_bgr=max_error, scenes=first, area_digest=digest.hexdigest(),
                mmcv_source=sha256(Path(photometric.__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, default=Path('experiment_reports/v197_coverage/frames.csv'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = probe(args.root, args.inventory)
    with args.out.open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True)
        out.write('\n')
    print(result)
