"""Test the v214 assignment-only training idea against the v196 strong alignment."""
import json
from tools.eval import cubic_v215 as registered, protocol_v214 as core

PROTOCOL = 'registered_student_teacher_association'
SOURCES = (registered,*registered.SOURCES,core,*core.SOURCES)
COMPARISONS = registered.COMPARISONS
ARMS = core.ARMS
Student = core.Student


def verify_inputs():
    base = registered.verify_inputs()
    teacher = json.loads(core.REPORT.read_text())
    if teacher.get('mode')!='public' or teacher.get('split')!='train':
        raise ValueError('Wrong teacher')
    return dict(**base,teacher=teacher['sha256'],manifest=core.ar.digest(core.REPORT))


def identity(arm,sources):
    if arm not in ARMS:
        raise ValueError('Unknown teacher comparison')
    return dict(**registered.identity(sources),teacher_sha256=sources['teacher'],
                supervision_manifest=sources['manifest'])


def windows(pack,split,arm,sources):
    identity(arm,sources)
    data = registered.windows(pack,split,arm,sources)
    if split=='train':
        core.attach(data,pack)
        if data.teacher_sha256!=sources['teacher']:
            raise ValueError('Wrong teacher alignment')
    elif split!='test' or hasattr(data,'teacher214') or getattr(data,'teacher_sha256',None) is not None:
        raise ValueError('Supervision not allowed at inference')
    return data


def restore(model,meta):
    registered.check_metadata(meta)
    info = meta['details']
    if any(info.get(k)!=v for k,v in identity(meta['mode'],info['inputs']).items()):
        raise ValueError('Unmatched registered assignment model')
    core.validate(model,meta,'v218',PROTOCOL)
