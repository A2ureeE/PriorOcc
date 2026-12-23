"""Check supervision accounting against the actual Next loss and renderer."""
from pathlib import Path
import runpy

import torch


ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / 'tools/eval'
audit = runpy.run_path(str(EVAL / 'audit_teacher_support.py'))['audit']
surface_ce = runpy.run_path(str(
    ROOT / 'projects/mmdet3d_plugin/models/model_utils/prior_supervision.py'))['surface_ce']


def test_training_support_matches_paired_and_weak_ce():
    near = torch.tensor([[[7, 4, 255, 7, 255]]])
    pairs = torch.tensor([[[[60, -1, -1, -1], [6, 58, 7, 99], [-1]*4,
                            [9, 61, 4, 12], [-1]*4]]])
    png = torch.tensor([[[11, 11, 255, 255, 7, 11, 7, 8, 8, 9]]], dtype=torch.uint8)
    report = audit(near, pairs, png, 7)
    assert report['all_measured'] == 3
    assert report['all_any_overlap'] == report['all_valid_but_absent'] == 1
    assert report['depth_ge_30m_measured'] == 2
    assert report['depth_ge_30m_no_valid_png'] == 1
    assert report['pseudo_only_patches'] == 1
    logits = torch.zeros(1, 17, 1, 5)
    logits[:, 7] = 1.
    far = pairs[..., 2]
    original = surface_ce(logits, near, png, second=(logits, far))
    # Flipping targets from 7 to 4 adds exactly one nat per full vote.
    measured = surface_ce(logits, near.masked_fill(near == 7, 4), png,
                          second=(logits, far.masked_fill(far == 7, 4)))
    weak = surface_ce(logits, near, png.masked_fill(png == 7, 4), second=(logits, far))
    assert torch.isclose(measured - original, torch.tensor(report['measured_ce_mass']))
    assert torch.isclose(weak - original, torch.tensor(report['pseudo_ce_mass']))


def test_missed_person_suppressed_only_in_unanchored_road_patch():
    def gradient(label, pixels):
        seg = torch.zeros(1, 17, 1, 1, requires_grad=True)
        pseudo = torch.full((1, 16, 16), 11)
        pseudo.view(-1)[:pixels] = 7
        surface_ce(seg, torch.tensor([label]), pseudo).backward()
        return seg.grad[0, 7].item()
    assert gradient(7, 0) == gradient(7, 64) < 0
    assert gradient(255, 0) > gradient(255, 8) > 0 > gradient(255, 16)


def test_instance_tracking_preserves_view_and_matches_split():
    probe = runpy.run_path(str(EVAL / 'probe_pedestrian_coverage.py'))
    sim = probe['study'].sim
    for noise in ('clean', 'yaw'):
        varied = noise == 'yaw'
        depth, labels, owner = sim.render(116000, varied=varied, instances=True)
        z, y = sim.render(116000, varied=varied)
        assert torch.equal(depth, z) and torch.equal(labels, y)
        groups = probe['visibility'](116000, noise)
        assert torch.equal(sum(owner == i for i in groups) > 0, labels == 7)
        _, samples, _ = sim.pixel_split(116000)
        q = sim.scene(116000, varied=varied).q
        assert torch.equal(q, sim.histogram(sim.CELL[samples], labels[samples], 17) / 20)
