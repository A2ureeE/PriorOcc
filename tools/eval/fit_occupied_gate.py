"""Learn when a frozen semantic winner deserves a voxel.

The deployed dual and flux shapes and their CUDA decision kernel stay unchanged.
Only the six training scenes are used to fit routes. Each decision family is
saved separately so downstream latency, confusion and motion tools apply.
"""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp
from tools.eval import forecast_counterfactual as joint
from tools.eval import report_priorocc_joint as report
from tools.eval import decompose_priorocc_iou as decompose


ROOTS = {
    'base':('v96_geometry','v96_both','v96_both'),
    'mirror':('v123/mirror','v123/mirror','v96_both'),
    'mentor':('v109_geometry','v109_both','v109_both'),
}
MODES = ('cc','ci','frozen','winner')
FREE = 17


def eligible(dual,semantic,y):
    """Binary log loss plus mean negative log of gate-weighted class overlaps.

    Only the semantic winner can claim a site. If it is wrong, opening the
    gate adds a false positive but cannot recover a true positive for y.
    The occupancy term still encourages recovery of real nonempty sites.
    """
    if dual.shape != semantic.shape or dual.shape!=(len(y),18) or y.ndim!=1:
        raise ValueError('Expected aligned class distributions and labels')
    winner = semantic.detach()[:,:FREE].argmax(-1)
    peak = dual[:,:FREE].amax(-1)
    total = peak+dual[:,FREE]
    # If all paths are unsupported, both heads return zeros. The fused
    # comparison breaks ties in favour of occupancy, with no gradient.
    gate = torch.where(total>0,peak/total.clamp_min(1e-12),torch.ones_like(total))
    correct = torch.where(y==FREE,1.-gate,gate)
    gt = gate.new_zeros(18).scatter_add_(0,y,torch.ones_like(gate))[:FREE]
    tp = gate.new_zeros(FREE).scatter_add_(0,winner,gate*(winner==y))
    fp_mass = gate.new_zeros(FREE).scatter_add_(0,winner,gate*(winner!=y))
    log_iou = tp.clamp_min(1.e-8).log()-(gt+fp_mass).clamp_min(1.).log()
    present = gt>0
    return -correct.clamp_min(1.e-8).log().mean()-(present*log_iou).sum()/present.sum().clamp_min(1)


def fit(samples,seed,epochs,reference):
    device = samples[0][0].device
    generator = torch.Generator(device=device).manual_seed(seed)
    original = fp.PathHead.restore('flux',reference).to(device).eval().requires_grad_(False)
    models = nn.ModuleDict(dict(cc=joint.JointReadout('coupled'),
                         frozen=fp.PathHead('dual'),winner=fp.PathHead('dual'))).to(device)
    opt = torch.optim.Adam(models.parameters(),lr=.03)
    logs = []
    for ep in range(epochs):
        indices = [torch.randperm(len(x),generator=generator,device=device) for x,_ in samples]
        risk = torch.zeros(len(models),device=device)
        steps = 0
        for offset in range(0,len(samples[0][0]),16384):
            opt.zero_grad(set_to_none=True)
            for k,(x,y) in enumerate(samples):
                ix = indices[k][offset:offset+16384]
                u,t = x[ix],y[ix]
                with torch.no_grad():
                    semantic = original(u,k)
                g = models['frozen'](u,k)
                losses = torch.stack((models['cc'](u,k,t),
                              fp.tr.objective(joint.policy(g,semantic),t),
                              eligible(models['winner'](u,k),semantic,t)))
                losses.sum().backward()
                risk += losses.detach()
            opt.step()
            steps += 1
        if not torch.isfinite(risk).all():
            raise ValueError('Non-finite fitting objective')
        logs.append(dict(zip(models,(risk/(steps*len(samples))).tolist())))
    cc = models['cc'].routes()['fixed_flux']
    result = {'cc':cc,'ci':dict(occupancy=cc['occupancy'],semantic=reference)}
    for name in ('frozen','winner'):
        result[name] = dict(occupancy=models[name].record(),semantic=reference)
    return result,logs


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run(args):
    from tools.eval.components_v134 import ci_upper_record

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bench = fp.tr.bench
    pack0,train,val,labels,masks = bench.load_mini('work_dirs/v86_rgb.pt',5)
    training,ta = fp.tr.fc.chronology(pack0,train)
    scenes,va = fp.tr.fc.chronology(pack0,val)
    if set(training)&set(scenes) or (len(ta),len(va))!=(206,138):
        raise ValueError('Unexpected split')
    args.out.mkdir(parents=True,exist_ok=False)
    folders = []
    for key in args.parents:
        weights,ref,model = ROOTS[key]
        name = 'Real_'+model
        reference = Path('experiment_reports')/ref
        pack = fp.forecast_inputs(pack0,name)
        paths = [Path('work_dirs')/weights/f'{name}_{s}.pth' for s in (0,1)]
        dst = {m:args.out/(key+'_'+m) for m in (*MODES,'upper')}
        for root in dst.values():
            root.mkdir()
        for seed,path in enumerate(paths):
            bench.verify_fold(path,5)
            parent = reference/(path.stem+'.json')
            data = json.loads(parent.read_text())
            fp.check_inputs(data,pack)
            expected = dict(model=name,fold=5,seed=seed,train_scenes=sorted(set(training)),
                train_anchors=len(ta),sha256=digest(path),ego='acceleration',epochs=8,samples=2048)
            if any(data[k]!=v for k,v in expected.items()):
                raise ValueError('Reference mismatch')
            network = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
            network.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            network.cuda().eval()
            obs = fp.observations(network,pack,train,data['ego'])
            samples = fp.training_samples(obs,ta,train,labels,masks,data['samples'],seed)
            outputs,logs = fit(samples,seed,data['epochs'],data['routes']['fixed_flux']['semantic'])
            outputs['upper'] = ci_upper_record(data['routes']['fixed_flux'],outputs['cc'])
            for mode,root in dst.items():
                entry = dict(data,decision=mode,routes=dict(fixed_flux=outputs[mode]),
                      training_rule_sha256=digest(Path(__file__)),parent_sha256=digest(parent),
                      loss_history=[r['cc' if mode in ('ci','upper') else mode] for r in logs])
                if mode=='upper':
                    entry['upper_rule_sha256'] = digest(Path(__file__).with_name('components_v134.py'))
                with (root/(path.stem+'.json')).open('x') as f:
                    json.dump(entry,f,indent=2,allow_nan=False)
            del samples,network
            print('Fitted',key,seed,logs[-1],flush=True)
        for mode,root in dst.items():
            print('Scoring',root.name,flush=True)
            fp.evaluate(Namespace(checkpoints=paths,out=root),pack,val,scenes,va,labels,masks)
        folders += [reference,*dst.values()]
        decompose.main(Namespace(base=reference/'fixed_flux',
            candidates=[r/'fixed_flux' for r in dst.values()],seeds=(0,1),
            out=args.out/(key+'_iou.csv')))
    report.run(folders,args.out/'summary',leave_one_out=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--parents',choices=ROOTS,nargs='+',default=list(ROOTS))
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v136'))
    args = ap.parse_args()
    if len(set(args.parents))!=len(args.parents):
        ap.error('Repeated spatial model')
    run(args)
