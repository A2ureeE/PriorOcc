"""Optional per-stream image reuse for overlapping 3-frame windows."""
import torch


class ImageWindow:
    """Use one instance per fixed eval model, precision and stream.

    Keep only t and t-1. Never cache depth, poses or BEV features because
    their projection depends on the new key frame. No parameters or hooks.
    """
    def __init__(self):
        self.previous = []
        self.current = []
        self.hits = self.lookups = 0
        self.owner = None

    def encode(self, model, img, index):
        if model.training or torch.is_grad_enabled():
            raise RuntimeError('Image reuse requires eval and no_grad')
        if self.owner is not None and self.owner is not model:
            raise ValueError('Use a separate ImageWindow per model')
        self.owner = model
        if index == 0:
            self.previous, self.current = self.current, []
        result = None
        if 0 < index <= len(self.previous):
            self.lookups += 1
            old, features = self.previous[index-1]
            if (old.device == img.device and old.dtype == img.dtype
                    and torch.equal(old, img)):
                self.hits += 1
                result = features
        if result is None:
            x, _ = model.image_encoder(img)
            seg = None
            if model.semantic_injector is not None:
                fused, seg = model.semantic_injector(x.flatten(0, 1))
                x = fused.reshape(*x.shape[:2], -1, *x.shape[-2:])
            result = x, seg
        if index < 2:
            self.current.append((img.clone(), result))
        else:
            self.previous.clear()
        return result
