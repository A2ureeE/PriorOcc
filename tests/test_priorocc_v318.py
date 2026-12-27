from pathlib import PureWindowsPath
from tools.eval import compare_v318 as trial


def test_control_has_a_portable_name_and_keeps_exact_signal(monkeypatch):
    sentinels = {k: object() for k in trial.rays.ray.MODES}
    monkeypatch.setattr(trial.prev, 'observe', lambda *args: (None, dict(sentinels)))
    _, cues = trial.Support().observe(*[None]*5)
    assert len(cues) == len(sentinels)
    assert cues['class_only'] is sentinels['aux']
    assert not any(PureWindowsPath(name).is_reserved() for name in trial.Support.arms)
    assert list(trial.Support.modes) == ['class_only','absolute','mean','ordered']
