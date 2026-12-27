"""Bounded-memory nuScenes keyframe index. No MMDetection, pickle or feature archive."""
import ast
from collections import namedtuple
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import re


CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
           'CAM_BACK', 'CAM_BACK_RIGHT')
LIDAR = 'LIDAR_TOP'
SENSORS = (*CAMERAS, LIDAR)
WHITE = re.compile(r'[ \t\n\r]*')
KEY = re.compile(r'^[a-zA-Z0-9_-]+$')
Shot = namedtuple('Shot', 'path timestamp width height pose calibration')
Split = namedtuple('Split', 'train val')
Index = namedtuple('Index', 'rows shots poses calibration hashes shared_logs global_interleavings')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def stream(path, hashes, chunk=1 << 20):
    """Decode a JSON array one member at a time and hash the original UTF-8 bytes."""
    decoder = json.JSONDecoder()
    digest = sha256()
    state, buffer, cursor = 'start', '', 0
    check(chunk > 0, 'Empty read buffer')
    with path.open('r', encoding='utf-8', newline='') as handle:
        while True:
            part = handle.read(chunk)
            digest.update(part.encode('utf-8'))
            buffer, cursor = buffer[cursor:]+part, 0
            while cursor < len(buffer):
                cursor = WHITE.match(buffer, cursor).end()
                if cursor == len(buffer):
                    break
                c = buffer[cursor]
                if state == 'start' and c == '[':
                    state = 'first'
                elif state in ('first', 'separator') and c == ']':
                    state = 'done'
                elif state == 'separator' and c == ',':
                    state = 'item'
                elif state in ('first', 'item') and c == '{':
                    try:
                        value, stop = decoder.raw_decode(buffer, cursor)
                    except json.JSONDecodeError:
                        if not part or len(buffer)-cursor > (8 << 20):
                            raise ValueError('Malformed or oversized record in '+str(path))
                        break
                    cursor, state = stop, 'separator'
                    yield value
                    continue
                else:
                    raise ValueError('Invalid array syntax in '+str(path))
                cursor += 1
            if not part:
                break
    check(state == 'done', 'Incomplete table '+str(path))
    hashes[path.name] = digest.hexdigest()


def sdk_partitions(version, path=None):
    """Use full train/val membership, including on the official mini intersection."""
    check(version in ('v1.0-trainval', 'v1.0-mini'), 'Expected trainval or the mini fixture')
    if path is None:
        spec = importlib.util.find_spec('nuscenes')
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError('Install the nuScenes devkit to locate its official scene lists')
        path = Path(next(iter(spec.submodule_search_locations)))/'utils/splits.py'
    need = {'train_detect', 'train_track', 'mini_train', 'mini_val', 'val', 'test'}
    seen = {}
    for node in ast.parse(path.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in need:
                names = ast.literal_eval(node.value)
                check(len(set(names)) == len(names) and name not in seen, 'Duplicate SDK entry')
                seen[name] = set(names)
    check(set(seen) == need, 'Incompatible SDK scene definitions')
    train, val = seen['train_detect'] | seen['train_track'], seen['val']
    check(not (train & val or (train | val) & seen['test']), 'Overlapping SDK partitions')
    if version == 'v1.0-mini':
        subset = seen['mini_train'] | seen['mini_val']
        check(subset <= train | val, 'Unexpected mini scene')
        train, val = train & subset, val & subset
    check(train and val, 'Empty SDK split')
    return Split(frozenset(train), frozenset(val))


def index_unique(rows, label):
    items = {}
    for r in rows:
        key = r['token']
        check(KEY.fullmatch(key) and key not in items, 'Invalid or duplicate '+label+' token '+key)
        items[key] = r
    return items


def chronology(scenes, samples, groups):
    """Follow scene links explicitly, never rely on global timestamp adjacency."""
    names = {r['name'] for r in scenes.values()}
    expected = groups.train | groups.val
    check(len(names) == len(scenes) and names == expected and not groups.train & groups.val,
          f'Unexpected scene set, missing {sorted(expected-names)[:3]}, extra {sorted(names-expected)[:3]}')
    ordered = Split([], [])
    covered, logs = set(), Split(set(), set())
    for s, scene in sorted(scenes.items(), key=lambda pair: pair[1]['name']):
        name = scene['name']
        check(KEY.fullmatch(name), 'Invalid scene name')
        split = 0 if name in groups.train else 1
        logs[split].add(scene['log_token'])
        token, prev = scene['first_sample_token'], ''
        start = len(ordered[split])
        previous_clock = -1
        while token:
            check(token in samples and token not in covered, 'Duplicate or missing sample '+token)
            r = samples[token]
            check(r['scene_token'] == s and r['prev'] == prev, 'Broken sample link '+token)
            stamp = r['timestamp']
            check(type(stamp) is int and stamp > previous_clock, 'Unordered camera sample '+token)
            row = dict(token=token, scene_token=s, scene_name=name, timestamp=stamp,
                       log_token=scene['log_token'], prev=prev, next=r['next'])
            ordered[split].append(row)
            covered.add(token)
            token, prev, previous_clock = r['next'], token, stamp
        check(prev and prev == scene['last_sample_token'] and
              len(ordered[split])-start == scene['nbr_samples'], 'Incomplete scene '+name)
    check(len(covered) == len(samples), 'Sample not on a scene chain')
    interleavings = []
    for rows in ordered:
        sorted_rows = sorted(rows, key=lambda r: r['timestamp'])
        interleavings.append(sum(bool(r['prev']) and (not i or r['prev'] != sorted_rows[i-1]['token'])
                                 for i, r in enumerate(sorted_rows)))
    return ordered, sorted(logs.train & logs.val), interleavings


def select_shots(rows, tokens, channels, filenames=None):
    """Keep only six camera and one LiDAR keyframe identity for every sample."""
    shots = {t: {} for t in tokens}
    seen, paths, wanted = set(), set(), {}
    for row in rows:
        if not row['is_key_frame']:
            continue
        c = row['calibrated_sensor_token']
        channel = channels[c]
        if channel not in SENSORS:
            continue
        name, token = row['filename'], row['sample_token']
        p = PurePosixPath(name)
        check(token in shots and channel not in shots[token], 'Duplicate or unexpected sensor '+token)
        check(len(p.parts) == 3 and p.parts[:2] == ('samples', channel)
              and p.name not in ('.', '..') and '\\' not in name and p.as_posix() == name,
              'Invalid sensor filename '+name)
        check(name not in paths and row['token'] not in seen, 'Reused keyframe '+name)
        check(p.name.endswith('.pcd.bin' if channel == LIDAR else '.jpg'), 'Wrong file type '+name)
        seen.add(row['token'])
        paths.add(name)
        pose, stamp = row['ego_pose_token'], row['timestamp']
        check(type(stamp) is int and stamp > 0, 'Invalid sensor clock')
        if filenames and filenames.get(token):
            suffix = '.pcd.bin' if channel == LIDAR else '.jpg'
            expected = f'{filenames[token]}__{channel}__{stamp}{suffix}'
            check(p.name == expected, 'Sensor filename/clock/log mismatch '+name)
        check(pose not in wanted or wanted[pose] == stamp, 'Conflicting pose clock '+pose)
        wanted[pose] = stamp
        shots[token][channel] = Shot(name, stamp, row.get('width'), row.get('height'), pose, c)
    for name, parts in shots.items():
        check(len(parts) == len(SENSORS), 'Incomplete seven-sensor keyframe '+name)
    return shots, wanted


def read_index(root, version):
    root = Path(root)
    groups = sdk_partitions(version)
    hashes = {}

    def read(key):
        return stream(root/version/(key+'.json'), hashes)

    scenes = index_unique(read('scene'), 'scene')
    logs = index_unique(read('log'), 'log')
    check(all(s['log_token'] in logs for s in scenes.values()), 'Missing drive log')
    samples = index_unique(read('sample'), 'sample')
    ordered, shared, interleavings = chronology(scenes, samples, groups)
    del samples
    sensors = {s: r['channel'] for s, r in index_unique(read('sensor'), 'sensor').items()}
    calibration = index_unique(read('calibrated_sensor'), 'calibration')
    channels = {c: sensors[v['sensor_token']] for c, v in calibration.items()}
    filenames = {r['token']: logs[r['log_token']].get('logfile') for side in ordered for r in side}
    shots, wanted = select_shots(read('sample_data'), filenames, channels, filenames)
    del filenames
    poses = {}
    for row in read('ego_pose'):
        key = row['token']
        if key not in wanted:
            continue
        check(key not in poses and row['timestamp'] == wanted[key], 'Mismatched pose '+key)
        poses[key] = (row['rotation'], row['translation'])
    check(len(poses) == len(wanted), 'Missing keyframe pose')
    return Index(ordered, shots, poses, calibration, hashes, shared, interleavings)


def eligible(rows, i):
    """Match the 3+4 target definition. Preserve every boundary as a current frame."""
    if i < 2 or i+4 >= len(rows):
        return False
    frame = rows[i]
    return all(rows[i+k]['scene_token'] == frame['scene_token'] and
               abs((rows[i+k]['timestamp']-frame['timestamp'])-500000*k) <= 300000
               for k in (-2, -1, 1, 2, 3, 4))


def attach_forecast(rows, root):
    for r in rows:
        r['occ_path'] = str(root/'gts'/r['scene_name']/r['token'])
    for i, row in enumerate(rows):
        row['forecast'] = None
        if eligible(rows, i):
            row['forecast'] = dict(
                history_indices=list(range(i-2, i+1)), future_indices=list(range(i+1, i+5)),
                history_tokens=[f['token'] for f in rows[i-2:i+1]],
                future_tokens=[f['token'] for f in rows[i+1:i+5]],
                future_occ_paths=[f['occ_path'] for f in rows[i+1:i+5]],
                horizons_sec=[.5, 1., 1.5, 2.])
