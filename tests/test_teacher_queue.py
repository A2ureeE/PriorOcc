"""Pure CPU validation of the v10.3 job graph. Never launch a training child."""
from pathlib import Path

import pytest

from tools.eval import run_v103_teacher as queue


def option(cmd, key):
    return cmd[cmd.index(key)+1]


def jobs():
    stages = [(key, list(map(str, cmd))) for key, cmd in queue.stages()]
    assert len(dict(stages)) == len(stages)
    return dict(stages)


def test_train_and_curve():
    schedule = jobs()
    assert list(schedule)[:2] == ['train', 'curve']
    train = schedule['train']
    assert train[0] == 'eval_real_nuscenes_v7.py'
    assert train[train.index('--variants')+1:train.index('--cache')] == [
        'Real_v90_early', 'Real_v103_add', 'Real_v103_fill', 'Real_v103_correct']
    for flag, value in (('--fold', '5'), ('--first-seed', '0'), ('--n-seeds', '2'),
                        ('--epochs', '6'), ('--lr', '0.001')):
        assert option(train, flag) == value
    curve = Path('experiment_reports/v103_curve.csv')
    assert Path(option(train, '--curve')) == curve
    assert schedule['curve'] == ['report_teacher_curve.py', str(curve), '--out',
                                 str(curve.with_name('v103_curve_report'))]


def test_matching_caches_and_paths():
    schedule = jobs()
    outputs = set()
    for key, cmd in schedule.items():
        if '--cache' in cmd:
            expected = 'mini_aligned.pt' if key == 'train' or key.endswith('_fit') else 'v86_rgb.pt'
            assert Path(option(cmd, '--cache')) == Path('work_dirs') / expected
        for flag in ('--save-dir', '--csv', '--curve', '--out'):
            if flag in cmd:
                dest = Path(option(cmd, flag))
                assert dest not in outputs and dest.name.startswith('v103_')
                outputs.add(dest)
    checkpoints = []
    for key, model in queue.CASES.items():
        fit, stream, motion, live = [schedule[key+'_'+s] for s in ('fit', 'rgb', 'motion', 'end')]
        paths = [str(Path('work_dirs/v103_geometry') / f'{model}_{s}.pth') for s in (0, 1)]
        checkpoints.extend(paths)
        assert fit[1:3] == motion[1:3] == paths
        assert fit[fit.index('--methods')+1:] == [
            'current', 'dual', 'flux', '--with-fixed', '--ego', 'acceleration']
        folder = Path('experiment_reports') / key
        assert option(fit, '--out') == option(motion, '--paths') == str(folder)
        for cmd in (stream, live):
            assert option(cmd, '--routes') == str(folder / (model+'_0.json'))
            assert option(cmd, '--checkpoint') == paths[0]
        assert option(stream, '--method') == 'all_paths'
        assert option(live, '--mode') == 'rgb'
    assert schedule['manifest'][1:9] == checkpoints


@pytest.mark.parametrize('complete', [False, True])
def test_reference_completion_and_fresh_denominator(monkeypatch, complete):
    monkeypatch.setattr(Path, 'is_file', lambda p: complete or p.name != 'motion.csv')
    monkeypatch.setattr(queue, 'csv_rows', lambda p: [{'run': 'v101_assign', 'method': 'fixed_flux'}])
    schedule = jobs()
    assert list(schedule)[-4:] == ['report', 'classes', 'geometry', 'compare']
    cmd = schedule['report']
    refs = [Path(p) for p in cmd[1:cmd.index('--out')]]
    assert [p.name for p in refs] == [
        'v103_early', 'v103_add', 'v103_fill', 'v103_correct', 'v90_early', 'v96_both', 'v98_layout',
        *(['v101_assign'] if complete else [])]
    assert '--leave-one-out' in cmd
    for stage in ('classes', 'geometry'):
        cmd = schedule[stage]
        assert cmd[1:cmd.index('--out')] == [str(p/'fixed_flux') for p in refs]
    assert schedule['compare'][2] == str(Path('experiment_reports/v103_joint/paired.csv'))


def test_preview_and_resume_do_not_launch(monkeypatch, capsys):
    monkeypatch.setattr(queue.run_v95.subprocess, 'run',
                        lambda *a, **kw: pytest.fail('Preview started a subprocess'))
    queue.main(['--list', '--start', 'v103_correct_fit'])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith('v103_correct_fit forecast_paths.py ')
    assert lines[-1].startswith('compare run_v103_teacher.py ')
    assert not any(row.startswith('train ') for row in lines)
