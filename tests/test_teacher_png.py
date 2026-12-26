"""Synthetic checks for the v10.3 PNG audit. No model or dataset required."""
from collections import Counter
import io

import numpy as np
from PIL import Image
import pytest
import torch

from tools.eval.audit_teacher_png import compare, pixel_counts


def test_palette_indices_are_not_color_values():
    image = Image.new('P', (1600, 900), 4)
    image.putpalette([0, 0, 0] * 256)
    stream, modes = io.BytesIO(), Counter()
    image.save(stream, format='PNG')
    hist, counts = pixel_counts(stream.getvalue(), modes)
    assert modes == {'P': 1}
    assert hist[4] == 1600 * 900
    assert (counts[4] == 256).all()


def test_legacy_gate_filters_before_renormalization():
    counts = np.zeros((1, 18, 1, 7), dtype=np.int64)
    counts[0, 4, 0] = [0, 2, 0, 1, 2, 3, 128]
    counts[0, 7, 0] = [0, 0, 0, 0, 0, 1, 128]
    counts[0, 8, 0] = [0, 0, 256, 2, 0, 0, 0]
    counts[0, 9, 0] = [0, 0, 0, 0, 1, 4, 0]
    counts[0, 17, 0] = 256 - counts.sum((0, 1, 2))
    cached = torch.zeros(1, 17, 1, 7, dtype=torch.float16)
    cached[0, 8, 0, 2] = 1
    cached[0, [4, 8], 0, 3] = torch.tensor([1/3, 2/3], dtype=torch.float16)
    cached[0, [4, 9], 0, 4] = torch.tensor([2/3, 1/3], dtype=torch.float16)
    cached[0, [4, 7, 9], 0, 5] = torch.tensor([3/8, 1/8, .5], dtype=torch.float16)
    cached[0, [4, 7], 0, 6] = .5
    stats, mass, err, tv = compare(counts, cached)
    assert stats['original_valid'] == 5
    assert stats['filtered_valid'] == 4
    assert stats['ignore_first_valid'] == 2
    assert stats['legacy_only_dropped'] == 1
    assert stats['postfilter_one_pixel'] == stats['postfilter_two_pixels'] == 1
    assert err == tv == 0
    assert mass[4] == 3.25 and mass[7] == .75 and mass.sum() == 4
    with pytest.raises(ValueError, match='cached values differ'):
        compare(counts, cached.flip(-1))
