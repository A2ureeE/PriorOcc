"""Opt-in certified readout for the fixed_flux RGB stream.

Use load_stream(checkpoint), then push_pixels with six RGB views and measured
calibration exactly as in stream_trained_camera. Send delta=None per scene.
"""
import json
from pathlib import Path

from tools.eval import certified_v188 as fast
from tools.eval import stream_trained_camera as live


class CertifiedStream(live.Stream):
    @classmethod
    def from_student(cls,student):
        stream = super().from_student(student)
        if stream.current_only or stream.read_rays or stream.paths[1]!=2:
            raise ValueError('The certified stream requires a two-frame fixed_flux student')
        stream._params = fast.prepare(stream.paths)
        stream._config = stream.paths
        return stream

    def reset(self):
        super().reset()
        self._cache = None

    def _read_paths(self,pair,motion,first):
        # Keep the original tensor alive (also held by self.previous).
        # An equal-shaped different frame must not reuse the old bounds.
        if (getattr(self,'_config',None) is not self.paths or len(pair)!=2
                or first!=(self._cache is None) or (not first and self._cache[0] is not pair[0])):
            raise ValueError('Mismatched stream frame or coefficients. Start a fresh stream.')
        desc = fast.describe(pair[1],self._params,True)
        if first:
            result = super()._read_paths(pair,motion,True)
        else:
            result = fast.predict(pair,motion,self._params,(self._cache[1],desc),True)
        self._cache = pair[1],desc
        return result


def load_stream(file,*,fused=True):
    file = Path(file)
    meta = json.loads(file.with_suffix('.json').read_text())
    stream = CertifiedStream.from_student(live.load_core(file,meta).cuda())
    if fused:
        from tools.eval.lift_inference_v152 import FusedSpatial
        stream.model = FusedSpatial(stream.model)
    return stream
