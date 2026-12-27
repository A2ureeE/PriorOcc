"""Choose how much RGB work to redo during backward. No changes to the v150 model state."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v150 as views

ARMS = ('replay_full', 'replay_early', 'replay_none')
SOURCES = (views, views.train.ar.adapter)


def encode(encoder, rgb, arm):
    if arm not in ARMS or encoder.training:
        raise ValueError('Expected a fixed-statistics RGB encoder and an explicit replay policy')
    if not torch.is_grad_enabled() or arm == 'replay_none':
        return encoder.encode(rgb, return_scales=False)
    if arm == 'replay_full':
        return checkpoint(encoder.encode, rgb, use_reentrant=False, return_scales=False)

    # Keep the expensive later layers' activations. Recompute only the stem
    # and first two stages, whose large feature maps are costly to retain.
    def early(x):
        return encoder.layer2(encoder.layer1(encoder.stem(x)))

    c3 = checkpoint(early, rgb, use_reentrant=False)
    c4 = encoder.layer3(c3)
    c5 = encoder.layer4(c4)
    l4 = encoder.lat0(c4)
    l5 = F.interpolate(encoder.lat1(c5), size=l4.shape[-2:], mode='nearest')
    return encoder.fpn0(l4 + l5)


class Student(views.Student):
    def configure(self, arm, seed):
        if arm not in ARMS or self.spatial.variant != views.train.BASE_MODEL or not self.use_history:
            raise ValueError('Expected the two-frame v96 student')
        super().configure('reflect', seed)
        self.arm = arm
        self.checkpointing = arm == 'replay_full'

    def _frame(self, frame, train):
        # Full and none run the original CUDA implementation with its native
        # switch. History and inference never need checkpointing.
        if not train or self.active_mask is None or self.arm != 'replay_early':
            return super()._frame(frame, train)
        rgb = views.reflect(frame.rgb, self.active_mask)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=rgb.is_cuda):
            feat = encode(self.encoder, rgb, self.arm)
        return self.spatial.forward_frame(views.reflect(feat, self.active_mask), None, frame.points,
                                          batch_size=len(rgb)//6, return_aux=True)


def runner():
    """Bind only the replay recipe in a private v175 namespace."""
    spec = spec_from_file_location('_student_run_v195_base', Path(__file__).with_name('student_run_v175.py'))
    run = module_from_spec(spec)
    spec.loader.exec_module(run)
    original = run.identity

    def recipe(tag):
        if tag not in ARMS:
            raise ValueError('Expected one of '+str(ARMS))
        return sys.modules[__name__]

    def identity(args, ds, val, paths):
        signature = original(args, ds, val, paths)
        signature.update(version='v195', transform='reflect')
        return signature

    run.recipe, run.identity = recipe, identity
    return run


if __name__ == '__main__':
    trainer = runner()
    parser = trainer.parser()
    parser.set_defaults(mode='replay_full')
    trainer.main(parser.parse_args())
