"""Train-log cross-fitting of past-only odometry. Future poses stay on the label side."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import twist_v172 as twist, clock_v167 as clock
from tools.eval.export_rgb_windows import digest

src,capture,m = clock.src,clock.capture,twist.motion


def observed(previous):
    if len(previous)!=3:
        raise ValueError('Only past and present permitted')
    return (np.asarray([capture.relative(previous[i+1][1],previous[i][1]).astype(np.float32)
                        for i in (0,1)]), np.diff([t/1.e6 for t,_ in previous]))


def target(now,labels):
    return np.asarray([m.fc.planar(capture.relative(later[1],now[1])) for later in labels])


def dense_rows(stream):
    stamps,poses = stream
    for i,t in enumerate(stamps):
        window = []
        for offset in range(-2,5):
            index = clock.closest(stamps,t+offset*500000)
            if index is None:
                break
            window.append((int(stamps[index]),poses[index]))
        if len(window)==7:
            if window[2][0]!=t or not (np.diff([r[0] for r in window])>0).all():
                raise ValueError('Noncausal or incomplete calibration')
            yield observed(window[:3]),target(window[2],window[3:])


def load():
    names,tokens,ids = src.chronology(src.RAW)
    streams,keys = clock.sweep_poses(names,tokens)
    logs = {r['name']:r['log_token'] for r in src.read(capture.ROOT/'scene.json')}
    if set(names[i] for i in ids)!=set(src.SIX) or len(ids)!=206:
        raise ValueError('Unexpected six-scene partition')
    if len({logs[n] for n in src.SIX})!=4:
        raise ValueError('Expected four independent training logs')
    return names,ids,streams,keys,logs


def key_window(keys,names,i):
    if i<2 or i+4>=len(names) or len(set(names[i-2:i+5]))!=1:
        raise ValueError('Window crosses a scene boundary')
    return observed(keys[i-2:i+1]),target(keys[i],keys[i+1:i+5])


def learn(records,logs,excluded):
    allowed = sorted(s for s in src.SIX if logs[s]!=excluded)
    if not allowed or len({logs[s] for s in allowed})<2:
        raise ValueError('Too few independent fitting logs')
    x,y,groups = [],[],[]
    for s in allowed:
        for (d,g),goal in records[s]:
            x.append(twist.features(d,g))
            y.append(goal)
            groups.append(logs[s])
    if excluded in groups:
        raise ValueError('Log crossed the fit boundary')
    return twist.fit(x,y,groups)


def predict(inputs,key,dense):
    d,g = inputs
    return dict(acceleration=m.predict(d,g,'acceleration'),rate=m.predict(d,g,'rate'),
                turn=m.predict(d,g,'turn'),stop=twist.bounded_arc(d,g),
                decay=twist.bounded_arc(d,g,decay=True),
                curve=twist.bounded_arc(d,g,curvature=True),
                learned=key.predict(d,g),dense=dense.predict(d,g))


def summarize(rows):
    summary = []
    for name in ('all',*src.SIX):
        for k in (1,2,3,4):
            frame = [r for r in rows if r['k']==k and name in ('all',r['scene'])]
            for method in dict.fromkeys(r['mode'] for r in frame):
                group = [r for r in frame if r['mode']==method]
                err = np.array([r['ring'] for r in group])
                summary.append(dict(scene=name,k=k,mode=method,n=len(group),
                              mean=float(err.mean()),median=float(np.median(err)),
                              p90=float(np.quantile(err,.9)),
                              positional=float(np.mean([r['pos'] for r in group])),
                              angular_deg=float(np.mean([r['yaw'] for r in group]))))
    return summary


def run(out):
    names,ids,streams,keys,logs = load()
    sparse = {s:[key_window(keys,names,i) for i in ids if names[i]==s] for s in src.SIX}
    dense = {s:list(dense_rows(streams[s])) for s in src.SIX}
    fits = {l:tuple(learn(bank,logs,l) for bank in (sparse,dense))
            for l in sorted({logs[n] for n in src.SIX})}
    rows = []
    for i in ids:
        name = names[i]
        inp = observed(keys[i-2:i+1])
        outputs = predict(inp,*fits[logs[name]])
        labels = target(keys[i],keys[i+1:i+5])
        for name2,poses in outputs.items():
            if not np.allclose(poses[0],np.eye(3)) or not np.isfinite(poses).all():
                raise ValueError('Nonfinite or inconsistent odometry predictions')
            for k,(a,b) in enumerate(zip(poses[1:],labels),1):
                da = a[:2,:2] @ b[:2,:2].T
                rows.append(dict(scene=name,anchor=i,k=k,mode=name2,ring=clock.ring(a,b),
                                 pos=float(np.linalg.norm(a[:2,2]-b[:2,2])),
                                 yaw=abs(float(np.degrees(np.arctan2(da[1,0],da[0,0]))))))
    stats = summarize(rows)
    out.mkdir(parents=True,exist_ok=False)
    src.save(out/'windows.csv',rows)
    src.save(out/'summary.csv',stats)
    meta = dict(dense={s:len(dense[s]) for s in dense},
                key={s:len(sparse[s]) for s in sparse},logs={s:logs[s] for s in src.SIX},
                source={f.name:digest(f) for f in map(Path,(__file__,twist.__file__,m.__file__,clock.__file__))})
    (out/'sources.json').write_text(json.dumps(meta,indent=2)+'\n')
    for row in stats:
        if row['scene']=='all' and row['k']==4:
            print(row['mode'],*(round(row[k],4) for k in ('mean','median','positional','angular_deg')))


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args().out)
