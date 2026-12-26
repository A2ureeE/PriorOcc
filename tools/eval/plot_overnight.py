"""Internal paired diagnostics. Run from the repository root, without network access."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

STUDIES = (
    (
        ('图像主干参与训练', '联合微调与冻结主干', 'v131', 'open', 'locked'),
        ('保留上一帧图像', '双帧与只看当前帧', 'v143', 'open', 'now'),
        ('按胜出类别判空', '改进判空与原判空', 'v143', 'winner', 'open'),
        ('增加车辆合组教师', '有教师与无教师', 'v141', 'group', 'open'),
    ),
    (
        ('按距离区分类别', '原模型与同格平均', 'v145', 'clean', 'ray'),
        ('保留远近排序方向', '顺序与反序', 'v145', 'rank', 'reverse'),
        ('保留柱内类别差异', '原模型与整柱平均', 'v145', 'clean', 'column'),
        ('保留峰值输入差异', '原模型与仅平均峰值输入', 'v145', 'clean', 'column_peak'),
    ),
)
METRICS = ('miou3d', 'miou4d')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(path, left, right):
    values = {}
    with path.open(encoding='utf-8', newline='') as file:
        for row in csv.DictReader(file):
            if (row['scene'] != 'all' or row['method'] != 'fixed_flux'
                    or row['run'] not in (left, right)):
                continue
            key = (row['run'], int(row['seed']))
            if key in values:
                raise ValueError(f'Duplicate paired observation in {path}')
            values[key] = tuple(float(row[m]) for m in METRICS)
    if set(values) != {(arm, seed) for arm in (left, right) for seed in (0, 1)}:
        raise ValueError(f'Expected complete pairs in {path}')
    return [[values[left, s][i] - values[right, s][i] for s in (0, 1)]
            for i in range(len(METRICS))]


def render(out, font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    fm.fontManager.addfont(font)
    plt.rcParams.update({'font.family': fm.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'svg.hashsalt': 'priorocc-night-v1',
                         'svg.fonttype': 'path', 'text.parse_math': False})
    out.mkdir(exist_ok=True, parents=True)
    ink, gray, grid = '#162E42', '#496174', '#DCE6EC'
    colors, marks = ['#0072B2', '#C45100'], ['o', 'D']
    fig = plt.figure(figsize=(15.2, 7.85), facecolor='white')
    fmt = dict(va='center', ha='left', transform=fig.transFigure)
    fig.text(.036, .932, '前置语义与历史图像，分别带来什么？',
             fontsize=22, color=ink, weight='bold', **fmt)
    fig.text(.036, .868, '两项 mIoU 的差值（百分点）   /   每组用前者减后者，右侧列出两次训练的平均差',
             fontsize=11.5, color=gray, **fmt)
    for i, label in enumerate(('当前 3D', '未来四步平均 4D')):
        x = .706 + .110*i
        fig.add_artist(plt.Line2D([x, x+.024], [.915, .915], marker=marks[i], ms=5.4,
                                   color=colors[i], lw=2, transform=fig.transFigure))
        fig.text(x+.035, .915, label, fontsize=11, color=ink, **fmt)
    records = []
    inputs = {}
    for j, rows in enumerate(STUDIES):
        x0 = .036 + .481*j
        title = ('A   同一起点，各微调三轮', 'B   固定模型，只改推理时的语义分配')[j]
        fig.text(x0, .773, title, fontsize=14.2, weight='bold', color=ink, **fmt)
        base, height = .233, .480
        ax = fig.add_axes([x0+.156, base, .226, height])
        ax.set_xlim(-.2, 2.2)
        ax.set_xticks([0, .5, 1, 1.5, 2], ['0', '+0.5', '+1.0', '+1.5', '+2.0'])
        ax.set_yticks([])
        ax.tick_params(axis='x', length=0, pad=8, labelsize=10, colors=gray)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='x', color=grid, lw=.85)
        ax.axvline(0, color='#657D91', lw=1.3)
        for k, (label, subtitle, version, left, right) in enumerate(rows):
            src = Path('experiment_reports')/version/'summary/scene_seed.csv'
            inputs[src.as_posix()] = digest(src)
            delta = extract(src, left, right)
            records.append(dict(panel='AB'[j], version=version, left=left, right=right,
                                by_seed=dict(zip(METRICS, delta))))
            y = (3.5-k)/4
            yc = base + y*height
            fig.text(x0, yc+.014, label, fontsize=11.7, color=ink, **fmt)
            fig.text(x0, yc-.022, subtitle, fontsize=9.5, color=gray, **fmt)
            for i, values in enumerate(delta):
                if not all(-.16 <= z <= 2.16 for z in values):
                    raise ValueError('Adjust both panels before plotting')
                dy = .038*(1-2*i)
                ax.plot(values, [y+dy]*2, color=colors[i], marker=marks[i], ms=5.6,
                        lw=2.1, transform=ax.get_xaxis_transform())
                fig.text(x0+.391, yc+dy*height, f'{statistics.mean(values):+.3f}',
                         fontsize=11, weight='bold', color=colors[i], **fmt)
            if k < 3:
                yline = yc-height/8
                fig.add_artist(plt.Line2D([x0, x0+.44], [yline, yline], lw=.65,
                                           color=grid, transform=fig.transFigure))
    fig.text(.036, .120, '每条短线连接两个训练种子的配对差值，重合时只显示一个点。线段仅表示两次观测的范围。',
             color=ink, fontsize=11, **fmt)
    fig.text(.036, .071, 'nuScenes mini  ·  反复使用的四个开发场景  ·  当前 162 帧，未来每步 138 个起点。右图只说明模型对信息的依赖程度。',
             color=gray, fontsize=10.5, **fmt)
    outputs = []
    for suffix in ('png', 'svg'):
        p = out/('priorocc_pairs.'+suffix)
        fig.savefig(p, dpi=128, metadata={'Date': None} if suffix == 'svg' else None)
        if suffix == 'svg':
            lines = p.read_text(encoding='utf-8').splitlines()
            p.write_bytes(('\n'.join(line.rstrip() for line in lines)+'\n').encode())
        outputs.append(dict(path=p.name, sha256=digest(p)))
    plt.close(fig)
    source = Path(__file__)
    build = dict(schema='priorocc.paired_inspection.v1', role='internal development only',
                 script=source.name, code_sha256=digest(source), inputs=inputs, outputs=outputs,
                 renderer='matplotlib '+matplotlib.__version__, font_sha256=digest(font),
                 mapping=dict(x='paired difference in mIoU points', group=METRICS,
                              marker=marks, color=colors, seeds=[0, 1], endpoints='raw observations',
                              annotation='two-seed arithmetic mean', x_range=[-.2, 2.2]),
                 analysis=dict(current=162, anchors=138, scenes=4, labels=17, fold=5),
                 comparisons=records)
    (out/'priorocc_pairs.json').write_text(json.dumps(build, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('doc/figures'))
    p.add_argument('--font', type=Path, default=Path('/mnt/c/Windows/Fonts/msyh.ttc'))
    a = p.parse_args()
    render(a.out, a.font)
