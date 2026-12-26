"""Matched, three-epoch raw-image interventions on the v131 training recipe."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train
from tools.eval import city_supervision as city, teacher_members as members
from tools.eval import report_priorocc_joint as report
from tools.eval.mini_scores import Writer
from tools.eval.export_rgb_windows import digest

ARMS = dict(v141=('soft','group','row'),v143=('mute','now','winner','joint'))
TEACHER = Path('work_dirs/v106_teacher.pt')


def teacher_mass(soft):
    # Same target as teacher_members.loss(..., 'soft'), six masses per 16x16
    # cell. Never normalize by the foreground fraction at this location.
    if soft.shape!=(6,19,32,88):
        raise ValueError('Expected six ordered cameras and the raw 19-way grid')
    q = city.distribution(soft)
    mass = q[:,(18,15,13,17,11,14)]
    mass[:,4] += q[:,12]
    if not torch.isfinite(mass).all() or mass.min()<0 or mass.sum(1).max()>1.00001:
        raise ValueError('Bad camera probabilities')
    return mass.contiguous()


def targets(indices,pack):
    data,signature = city.load(TEACHER,indices,pack['gt_paths'])
    result = {Path(pack['gt_paths'][i]).parent.name:teacher_mass(q) for i,(_,q) in data.items()}
    if len(result)!=len(indices):
        raise ValueError('Teacher identity collision')
    return result,signature


def extra(s,mass,mode):
    if mode=='soft':
        return -(mass.detach()*s[:,members.MEMBERS].float().log_softmax(1)).sum(1).mean()
    if mode not in ('group','row'):
        raise ValueError('Unknown teacher transfer')
    if mode=='row':
        mass = members.row_control(mass.detach())
    return members.vehicle_group(s,mass,'ordinary')


class MemberStudent(train.ar.core.CameraStudentCore):
    """Training-only behavior. No new tensors in the state dict."""
    def _losses(self,inputs,t,y,dp,aux,previous):
        losses = super()._losses(inputs,t,y,dp,aux,previous)
        if self.projector.split!='train' or 'loss_foreground' not in losses:
            raise ValueError('Missing coarse supervision')
        z = aux['s_vis_log']
        mass = torch.cat([self.projector.members[token] for token in inputs.tokens]).to(z.device)
        losses['loss_member'] = .25*extra(z,mass,self.member_mode)
        return losses


def student(arm,seed,source,data):
    if arm in ARMS['v141']:
        model = train.ready('teacher',seed,source,data,
            build=lambda v:MemberStudent(v,train.ar.BACKBONE,samples=train.SAMPLES))
        model.member_mode = arm
    elif arm in ('now','winner','joint'):
        model = train.ready('open',seed,source,data)
        model.use_history = arm!='now'
        model.temporal_objective = 'independent' if arm=='now' else arm
    else:
        raise ValueError('Unknown training recipe')
    return model


def source_for(arm,seed,work):
    if arm=='mute':
        return Path('work_dirs/v131_finetune/open')/f'student_{seed}.pt'
    return work/arm/f'student_{seed}.pt'


def checked(arm,seed,path,origin,details):
    meta = json.loads(path.with_suffix('.json').read_text())
    ckpt,route,_ = origin
    if (meta['seed']!=seed or meta['fold']!=5 or meta['epochs']!=3 or meta['batch']!=train.BATCH or
            meta['sha256']!=digest(path) or meta['windows']!=digest(train.ar.MANIFEST) or
            meta['backbone_origin']!=digest(train.ar.BACKBONE) or
            meta['spatial_origin']!=digest(ckpt) or meta['route_origin']!=digest(route)):
        raise ValueError('Wrong student source')
    if arm=='mute':
        if meta['mode']!='open':
            raise ValueError('Use v131 open for the fixed-student intervention')
        return dict(meta,mode='mute',use_history=False,intervention='previous image omitted at inference')
    if meta['mode']!=arm or meta['details']!=details or not path.with_suffix('.optimizer.pt').is_file():
        raise ValueError('Unexpected recipe or missing optimizer')
    return meta


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ar = train.ar
    tag = args.experiment
    modes = ARMS[tag]
    out = Path('experiment_reports')/tag
    work = Path('work_dirs')/(tag+'_finetune')
    if out.exists() or (work.exists() and not args.resume):
        raise FileExistsError('Use fresh paths or resume fully saved matching train runs')
    checks = json.loads(Path('experiment_reports/v131_audit.json').read_text())
    if checks['input_manifest']!=digest(ar.MANIFEST) or checks['foreground']!=digest(ar.FOREGROUND):
        raise ValueError('Input manifest changed')
    original = train.b.input_cache(ar.BASE,mmap=True)
    tr,val = train.b.scene_split(original['scenes'],5)
    origin = {s:train.origin(s,original,tr) for s in (0,1)}
    pack = {k:original[k] for k in ('gt_paths','scenes','has_prev','K','s2e')}
    del original
    data = ar.Windows(pack,'train')
    ar.geometry(pack,data)
    test = ar.Windows(pack,'test')
    ar.geometry(pack,test)
    details = dict(experiment=tag,trial=digest(Path(__file__)),shared=digest(Path(train.__file__)),
                   core=digest(Path(ar.core.__file__)))
    if tag=='v141':
        data.foreground = ar.ForegroundTable(ar.FOREGROUND)
        data.members,details['raw_teacher'] = targets(tr,pack)
        if set(data.foreground.index)!=set(data.members):
            raise ValueError('Fine and coarse targets disagree on training sample IDs')
        details['teacher_loss'] = digest(Path(members.__file__))
        details['extra_target_bytes_per_frame'] = 6*6*16*44*4
    else:
        from tools.eval import fit_occupied_gate as gates, fit_prior_decisions as decisions
        details.update(eligible=digest(Path(gates.__file__)),routed=digest(Path(decisions.__file__)))
    for mode in modes:
        for seed in (0,1):
            path = source_for(mode,seed,work)
            if mode!='mute' and not (args.resume and path.is_file()):
                model = student(mode,seed,origin[seed],data)
                train.save(mode,seed,origin[seed],data,3,path,model=model,details=details)
                del model
                gc.collect()
                torch.cuda.empty_cache()
            checked(mode,seed,path,origin[seed],details)
    del data
    labels,masks = train.score_targets(pack,val)
    folders = [out.parent/'v131/open']
    if tag=='v141':
        folders.append(out.parent/'v131/teacher')
    for mode in modes:
        with Writer(out/mode,pack,val) as w:
            for seed in (0,1):
                path = source_for(mode,seed,work)
                meta = checked(mode,seed,path,origin[seed],details)
                w.score(meta,labels,masks,train.predictions(path,meta,test))
        folders.append(out/mode)
    report.run(folders,out/'summary',leave_one_out=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('experiment',choices=ARMS)
    ap.add_argument('--resume',action='store_true')
    run(ap.parse_args())
