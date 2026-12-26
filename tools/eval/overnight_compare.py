"""Rebuild the offline mini comparison from per-frame confusion counts."""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


PAIRS = [
    ('v131/open','v131/locked','图像主干一起训练有用吗？','同一起点各微调三轮，只放开当前图像的主干反传。'),
    ('v143/winner','v131/open','改变判空规则的训练方式有用吗？','让负责判断有无物体的分支考虑最终胜出的类别。输入和推理计算量保持相同。'),
    ('v143/winner','v131/locked','两项改动合起来有多大？','同时开放图像主干并改变判空训练，两项贡献不能简单相加。'),
    ('v131/open','v143/now','上一帧图像有用吗？','双方保留过去两次自车运动。对照微调时只看当前图像，但起始权重曾见过图像历史。'),
    ('v131/teacher','v131/open','增加前景教师有用吗？','仅训练时额外看离线分割，推理依然只读六路图像、标定和过去的运动。'),
    ('v141/group','v131/open','教师把车辆合到一组会更好吗？','训练时叠加前景保护与组内软监督，教师不直接决定车种。'),
    ('v131/open','v146/stop','未来监督也该训练空间网络吗？','对照阻断从未来四步回到当前空间网络的梯度，预测时的两条路径保持相同。'),
    ('v148/local','v131/open','在每个距离选择教师意见有用吗？','只在训练时接受与原任务方向一致的意见，逐个深度判断。'),
    ('v148/local','v148/shift','教师指出的位置重要吗？','对照将教师分割在各相机同一行横移半幅，微调其余部分相同。'),
    ('v148/local','v148/ray','不同距离应该分别听取教师意见吗？','对照在同一条射线上共享接受教师意见的程度。'),
    ('v150/longer','v131/open','把微调从三轮增加到六轮会怎样？','从同一初值重新开始，延长训练并重新安排学习率。两组更新量不同。'),
    ('v150/reflect','v150/longer','镜像增强有用吗？','同样微调六轮。只在图像编码时翻转，进入二维先验前还原。推理无需翻转。'),
    ('v150/reflect','v131/open','延长训练并加入镜像会怎样？','两组从相同权重起步。方案同时改变训练轮数、学习率日程和图像增强。'),
    ('v150/reflect','v131/locked','从冻结主干到镜像六轮提高了多少？','从同一初值开始。开放当前图像主干、增加训练量并加入镜像，对照训练用时更短。'),
    ('v150/longer','v143/winner','原图六轮和三轮判空哪个分数高？','两组的训练量和判空训练不同。保留相同的推理结构与历史输入。'),
    ('v150/reflect','v143/winner','六轮镜像和三轮判空哪个分数高？','两组的训练量、图像增强及判空训练均不同，适合选模型，不能单独归因。'),
    ('v156/cover','v143/winner','让小类别参加每次可用的监督有帮助吗？','抽取总数不变。分层抽取后恢复各类的实际体素数量，软交并比的帧间权重也有变化。'),
    ('v156/cover','v131/open','分层抽样和判空训练合起来怎样？','同样三轮。两项同时改变，单独判断抽样的作用时请选择与胜出类别判空的比较。'),
    ('v158/mentor','v131/open','把教师放在早期训练有用吗？','早期使用教师并拟合对应的时间读出，最后同样放开图像主干，均不需要在线教师。'),
    ('v160/protect','v148/local','限制教师改变车种排序有用吗？','只允许教师直接修正共同类别，并保护三种车辆的相对分数梯度。两组都有离线教师。'),
    ('v160/protect','v131/open','保护车种后的教师能胜过无教师吗？','两组都保留学生的二维分割和几何监督，只有前者在微调时使用离线教师。'),
]
NAMES = dict(locked='冻结图像主干',open='联合微调',winner='按胜出类别判空',now='单帧微调',
             teacher='前景教师',group='车辆合组教师',stop='切断未来反馈',local='按距离选教师',
             shift='错位教师',ray='整射线选择',longer='原图六轮',reflect='镜像六轮',
             cover='分层抽样',mentor='早期教师',protect='保护车种差异')
DYNAMIC = [2,3,4,5,6,7,9,10]
TRAIN = ['scene-'+s for s in ('0061','0655','0757','1077','1094','1100')]
DEV = {'scene-'+s for s in ('0103','0553','0796','0916')}


def values(cm):
    tp = cm.diagonal()[:17]
    cls = 100*tp/np.maximum(1,cm.sum(0)[:17]+cm.sum(1)[:17]-tp)
    geo = 100*cm[:17,:17].sum()/max(1,cm.sum()-cm[17,17])
    return np.r_[cls.mean(),geo,cls[DYNAMIC].mean(),cls]


def check_recipe(reference, name, seed, meta):
    """Match the RGB and supervision budget, allowing the named ablations."""
    expected = 6 if name in {'v150/longer','v150/reflect'} else 3
    if (meta['epochs']!=expected or meta['ego']!='acceleration'
            or meta.get('use_history',True)!=(name!='v143/now')
            or [r['epoch'] for r in meta['training']]!=list(range(1,expected+1))):
        raise ValueError('Unexpected epoch or motion settings '+name)
    for field in ('windows','backbone_origin','spatial_origin','route_origin'):
        if name=='v158/mentor' and field in ('spatial_origin','route_origin'):
            continue
        key = (field,seed if field in ('spatial_origin','route_origin') else None)
        if not meta[field] or reference.setdefault(key,meta[field])!=meta[field]:
            raise ValueError('Mismatched '+field+' for '+name)


def paired(root, reference, name):
    base = root/name
    p = base/'counts.csv.gz'
    cols = ['seed','scene','anchor','target','method','step']+[
        f'gt{i}_pred{j}' for i in range(18) for j in range(18)]
    cms = np.zeros((2,5,18,18),dtype=np.int64)
    indices = {}
    with gzip.open(p,'rt') as f:
        if f.readline().strip().split(',')!=cols:
            raise ValueError('Incorrect count columns')
        for line in f:
            s,scene,a,t,method,k,data = line.split(',',6)
            s,a,t,k = map(int,(s,a,t,k))
            key = (s,scene,a,k)
            mat = np.fromstring(data,sep=',',dtype=np.int64).reshape(18,18)
            if (key in indices or s not in (0,1) or method!='fixed_flux' or t!=a+k
                    or not 0<=k<=4 or scene not in DEV or mat.min()<0):
                raise ValueError('Unexpected evaluation row')
            hist = tuple(mat.sum(1))
            if reference.setdefault((scene,t),hist)!=hist:
                raise ValueError('Mismatch in evaluated labels')
            indices[key] = t
            cms[s,k] += mat
    for seed in (0,1):
        ids = {a:scene for s,scene,a,k in indices if s==seed and k==0}
        anchors = {a for a,v in ids.items() if ids.get(a-2)==v==ids.get(a+4)}
        if (len(ids)!=162 or len(anchors)!=138 or set(ids.values())!=DEV or
              any({a for s,scene,a,h in indices if h==k and s==seed}!=anchors for k in range(1,5))
              or any(ids[a]!=scene or ids[t]!=scene for (s,scene,a,k),t in indices.items() if s==seed)):
            raise ValueError('Incomplete camera or forecast support')
    if reference.setdefault('index',indices)!=indices:
        raise ValueError('Unpaired indices')
    stats = np.asarray([[values(m) for m in seq] for seq in cms])
    # Independently check the stored support, model identity and computed metrics.
    checked = Counter()
    files = {}
    with (base/'metrics.csv').open() as f:
        for r in csv.DictReader(f):
            if r['scene']=='full_3d':
                k = 0
            elif r['scene']=='all' and float(r['seconds'])>0:
                k = int(float(r['seconds'])*2)
            else:
                continue
            s = int(r['seed'])
            key = (s,k)
            checked[key] += 1
            token = (r['model'],r['checkpoint_sha256'])
            if (r['method']!='fixed_flux' or files.setdefault(s,token)!=token or
                    int(r['anchors'])!=(138 if k else 162)):
                raise ValueError('Stored summary mismatch')
            np.testing.assert_allclose(stats[s,k,:3],[float(r[c]) for c in ('miou17','geo','dynamic8')],
                                       rtol=0,atol=1.e-8)
    if checked!=Counter((s,k) for s in range(2) for k in range(5)):
        raise ValueError('Missing summary')
    curve = []
    for s,(model,checksum) in sorted(files.items()):
        meta = json.loads((base/f'{model}_{s}.json').read_text())
        check_recipe(reference,name,s,meta)
        if (meta['train_scenes']!=TRAIN or meta['sha256']!=checksum or meta['seed']!=s
                or meta['mode']!=base.name or meta['samples']!=4096 or meta['batch']!=4
                or meta['fold']!=5 or meta['train_anchors']!=206
                or any(r['actual_samples']!=206 or r['batches']!=52 for r in meta['training'])):
            raise ValueError('Unexpected recipe '+name)
        curve += meta['training']
    stats = np.concatenate((stats[:,:1],stats[:,1:].mean(1,keepdims=True),stats[:,1:]),axis=1)
    return dict(title=NAMES[base.name], name=name, seeds=stats.round(9).tolist(),
                epochs=len(curve)//2, peak=max(r['peak_mib'] for r in curve),
                seconds=sum(r['seconds'] for r in curve)/2,
                counts_sha256=sha256(p.read_bytes()).hexdigest())


def build(root, allowed, out):
    reference, methods, questions = {},{},[]
    for a,b,label,note in PAIRS:
        if any(path.split('/')[0] not in allowed for path in (a,b)):
            continue
        for path in (a,b):
            if path not in methods:
                methods[path] = paired(root,reference,path)
        questions.append([a,b,label,note])
    if not questions or set(allowed)!={s.split('/')[0] for s in methods}:
        raise ValueError('Incomplete selection')
    data = json.dumps(dict(models=methods,questions=questions),ensure_ascii=False,
                      separators=(',',':'),allow_nan=False)
    source = Path(__file__).with_name('overnight_compare.html.in').read_text(encoding='utf8')
    if source.count('@@MEASUREMENTS@@')!=1:
        raise ValueError('Unexpected template')
    out.write_bytes(source.replace('@@MEASUREMENTS@@',data.replace('<','\\u003c')).encode('utf8'))
    print(len(methods),'models,',len(questions),'comparisons,',len(reference['index']),'rows per model')
    for r in methods.values():
        print(r['name'],np.mean(r['seeds'],axis=0)[:2,0].round(4),round(r['seconds'],1))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies',nargs='+')
    parser.add_argument('--root',type=Path,default=Path('experiment_reports'))
    parser.add_argument('--out',type=Path,default=Path('doc/priorocc_overnight_compare.html'))
    args = parser.parse_args()
    build(args.root,args.studies,args.out)
