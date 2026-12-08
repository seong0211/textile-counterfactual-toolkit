"""Portable configuration, provenance and result serialization."""
import csv
import hashlib
import json
import re
from pathlib import Path

CLASS_NAMES = ['Normal', 'Skipped stitch', 'Broken stitch', 'Pinched fabric',
               'Crooked seam', 'Thread sagging', 'Puckering', 'Stain & damage',
               'Needle mark', 'Bobbin thread pulling up', 'Overlapped stitch']
CHECKPOINT_CLASS_NAMES = ['정상', '봉비', '봉탈', '찝힘', '꿀렁', '실뜸',
                          '퍼커링', '오염및손상', '바늘자국', '밑실보임', '이중박음']
ARCHITECTURES = ['convnext_tiny', 'resnet50', 'efficientnet_v2_s']
CONDITIONS = {
    'Reference': dict(generator='unet', stochastic=True, mse_lambda=10.0),
    'A1': dict(generator='unet', stochastic=False, mse_lambda=10.0),
    'A2': dict(generator='unet', stochastic=True, mse_lambda=1.0),
    'A3': dict(generator='unet', stochastic=True, mse_lambda=100.0),
    'A4': dict(generator='segnet', stochastic=True, mse_lambda=10.0),
}

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)

def write_csv(path, rows, fields=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'Use a simple ASCII identifier: {value!r}')
    return value

def repeat_metadata(record, default_trial=None):
    """Keep source trials; never infer a historical architecture-specific mapping.

    Missing reporting labels fall back to the recorded trial, with that choice
    explicitly identified. A default trial is only used for new configurations.
    """
    trial = record.get('trial', default_trial)
    repeat = record.get('report_repeat', trial)
    for name, value in [('trial', trial), ('report_repeat', repeat)]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{name} must be a positive integer: {value!r}')
    source = record.get('report_repeat_source',
                        'explicit' if 'report_repeat' in record else 'trial_fallback')
    if source not in {'explicit', 'trial_fallback'}:
        raise ValueError(f'Unknown report_repeat_source: {source!r}')
    if source == 'trial_fallback' and repeat != trial:
        raise ValueError('A fallback report_repeat must equal the recorded trial.')
    return dict(trial=trial, report_repeat=repeat, report_repeat_source=source)

def normalize_generator_repeats(generators):
    """Validate one generator per trial/report label within each experiment group."""
    normalized = []
    trial_keys, report_keys = set(), set()
    for generator in generators:
        item = dict(generator, **repeat_metadata(generator, default_trial=1))
        scope = (item.get('condition', 'Reference'), item['guiding_classifier'], item['target'])
        trial_key, report_key = scope+(item['trial'],), scope+(item['report_repeat'],)
        if trial_key in trial_keys:
            raise ValueError(f'Duplicate generator trial in experiment group: {trial_key}')
        if report_key in report_keys:
            raise ValueError(f'Duplicate generator report_repeat in experiment group: {report_key}')
        trial_keys.add(trial_key); report_keys.add(report_key)
        normalized.append(item)
    return normalized

def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    base = path.parent
    for c in config.get('classifiers', []):
        c['checkpoint'] = str((base / c['checkpoint']).resolve())
        for key in ['train_dir', 'validation_dir']:
            if key in c:
                c[key] = str((base / c[key]).resolve())
    for g in config.get('generators', []):
        g['checkpoint'] = str((base / g['checkpoint']).resolve())
    if 'images_csv' in config:
        image_list = (base / config['images_csv']).resolve()
        with image_list.open(encoding='utf-8-sig', newline='') as stream:
            config['images'] = list(csv.DictReader(stream))
        for image in config['images']:
            image['path'] = str((image_list.parent / image['path']).resolve())
            safe_id(image['id'])
        ids = [i['id'] for i in config['images']]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Image IDs must be nonempty and unique.')
    names = [c['name'] for c in config['classifiers']]
    if len(names) != len(set(names)) or set(names) != set(ARCHITECTURES):
        raise ValueError('Provide exactly the three supported classifier architectures.')
    gids = []
    for g in config.get('generators', []):
        gids.append(safe_id(g['id']))
        if g['guiding_classifier'] not in names or not 1 <= g['target'] <= 10:
            raise ValueError('Invalid guiding classifier or target class.')
        if g.get('condition', 'Reference') not in CONDITIONS:
            raise ValueError('Unknown ablation condition.')
        expected = CONDITIONS[g.get('condition', 'Reference')]['generator']
        if g.get('architecture', expected) != expected:
            raise ValueError('Generator architecture does not match condition.')
        g['architecture'] = expected
    if len(gids) != len(set(gids)):
        raise ValueError('Generator IDs must be unique.')
    config['generators'] = normalize_generator_repeats(config.get('generators', []))
    config['checkpoint_class_names'] = config.get('checkpoint_class_names', CHECKPOINT_CLASS_NAMES)
    if len(config['checkpoint_class_names']) != 11:
        raise ValueError('Expected eleven ordered checkpoint class names.')
    config['_config_sha256'] = sha256(path)
    return config
