"""Paper-specific summaries, separate from the existing generator-level statistics.

Only input records are aggregated. Protocol constants describe the experimental
design, not observed/published results. Completeness flags apply to each output
row's scope and do not certify identity with the historical dataset or weights.
"""
from collections import defaultdict
import json
import math
import statistics as st
from .io import (ARCHITECTURES, CLASS_NAMES, CONDITIONS, repeat_metadata,
                 normalize_generator_repeats)

PAPER_IMAGES = 143
PAPER_REFERENCE_RUNS = 5
PAPER_ABLATION_RUNS = 1
PAPER_TARGETS = set(range(1, 11))

FIGURE9_FIELDS = [
    'guiding_classifier', 'target', 'target_name', 'n_images', 'n_runs', 'n_cases',
    'reward_max', 'reward_avg', 'reward_min', 'loss_max', 'loss_avg', 'loss_min',
    'mse_mean', 'changed_pixels_mean', 'changed_percent_mean', 'paper_protocol_complete',
    'trial_ids', 'report_repeat_ids', 'repeat_mapping', 'report_repeat_source',
]
TABLE4_FIELDS = [
    'guiding_classifier', 'condition', 'n_targets', 'n_cases', 'mean_reward',
    'target_class_hits', 'target_class_hit_rate_percent', 'mean_mse',
    'mean_changed_pixels', 'mean_changed_percent', 'paper_protocol_complete',
    'n_images_min', 'n_images_max', 'n_runs_min', 'n_runs_max', 'repeat_mapping_by_target',
]
OUTCOME_FIELDS = [
    'guiding_classifier', 'n_cases', 'cap_count', 'cap_percent', 'subcap_hit_count',
    'subcap_hit_percent', 'target_miss_count', 'target_miss_percent',
    'target_hit_rate_percent', 'paper_protocol_complete',
]

def validate_paper_records(rows, expected_generators=None, expected_image_ids=None):
    """Normalize repeat labels and require a rectangular image x run grid per group.

    With declared metadata, an entirely absent run/image is also detected. Older
    files without a declaration can only be checked against the observed grid;
    a smaller consistent grid is retained and marked as partial in paper tables.
    """
    normalized, groups = [], {}
    owners, case_metadata, seen_predictions = {}, {}, set()
    semantic_predictions = set()
    for raw in rows:
        row = dict(raw, **repeat_metadata(raw))
        condition, guide, target = row['condition'], row['guiding_classifier'], row['target']
        evaluator = row['evaluation_classifier']
        if condition not in CONDITIONS or guide not in ARCHITECTURES or evaluator not in ARCHITECTURES:
            raise ValueError('Unknown condition or classifier in prediction record.')
        if isinstance(target, bool) or not isinstance(target, int) or target not in PAPER_TARGETS:
            raise ValueError('Prediction target must be an integer in 1..10.')
        is_self = guide == evaluator
        if row['self_evaluation'] not in (True, False) or row['self_evaluation'] != is_self:
            raise ValueError('self_evaluation disagrees with guiding/evaluation classifier names.')
        for key in ['target_hit', 'cap_achievement']:
            if row[key] not in (0, 1):
                raise ValueError(f'{key} must be 0 or 1.')
        if row['cap_achievement'] and not row['target_hit']:
            raise ValueError('Cap achievement must also be a target-class hit.')
        if 'predicted_class' in row and bool(row['target_hit']) != (row['predicted_class'] == target):
            raise ValueError('target_hit disagrees with the recorded predicted class.')
        scope = (condition, guide, target)
        identity = scope+(row['trial'], row['report_repeat'], row['report_repeat_source'])
        gid = row['generator_id']
        if gid in owners and owners[gid] != identity:
            raise ValueError(f'Inconsistent generator/repeat metadata: {gid}')
        owners[gid] = identity
        case_id, image_id = row['case_id'], row['image_id']
        if not isinstance(image_id, str) or not image_id:
            raise ValueError('A nonempty image_id is required for per-image statistics.')
        signature = (gid, image_id, identity)
        if case_id in case_metadata and case_metadata[case_id] != signature:
            raise ValueError(f'Inconsistent case metadata across evaluators: {case_id}')
        case_metadata[case_id] = signature
        prediction_key = (case_id, evaluator)
        semantic_key = scope+(image_id, row['trial'], evaluator)
        if prediction_key in seen_predictions or semantic_key in semantic_predictions:
            raise ValueError('Duplicate image/trial/evaluator prediction.')
        seen_predictions.add(prediction_key); semantic_predictions.add(semantic_key)
        normalized.append(row)
        if not is_self:
            continue
        for key in ['reward', 'native_loss', 'mse_normalized', 'changed_pixels', 'changed_percent']:
            if isinstance(row[key], bool) or not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
                raise ValueError(f'Nonfinite or invalid paper metric: {key}')
        group = groups.setdefault(scope, dict(rows=[], runs={}, trial_to_report={}))
        trial, repeat = row['trial'], row['report_repeat']
        if trial in group['trial_to_report'] and group['trial_to_report'][trial] != repeat:
            raise ValueError('A trial maps to multiple report_repeat values.')
        group['trial_to_report'][trial] = repeat
        run = group['runs'].setdefault(repeat, dict(trial=trial, generator_id=gid,
                    report_repeat=repeat, report_repeat_source=row['report_repeat_source'], images={}))
        if run['trial'] != trial or run['generator_id'] != gid:
            raise ValueError(f'Duplicate report_repeat within {scope}: {repeat}')
        if image_id in run['images']:
            raise ValueError(f'Duplicate image within repeat: {scope}, {repeat}, {image_id}')
        run['images'][image_id] = row
        group['rows'].append(row)

    expected_images = None
    if expected_image_ids is not None:
        expected_images = set(expected_image_ids)
        if not expected_images or len(expected_images) != len(expected_image_ids):
            raise ValueError('Declared image IDs must be nonempty and unique.')
    for scope, group in groups.items():
        run_sets = [set(run['images']) for run in group['runs'].values()]
        images = run_sets[0]
        if any(s != images for s in run_sets[1:]):
            raise ValueError(f'Missing images or unequal image sets across repeats: {scope}')
        if expected_images is not None and images != expected_images:
            raise ValueError(f'Observed images differ from the declared evaluation set: {scope}')
        group.update(image_ids=images, n_images=len(images), n_runs=len(group['runs']))

    if expected_generators is not None:
        expected = normalize_generator_repeats(expected_generators)
        expected_by_id = {g['id']: g for g in expected}
        if len(expected_by_id) != len(expected):
            raise ValueError('Duplicate declared generator ID.')
        observed = {run['generator_id']: (scope, run)
                    for scope, group in groups.items() for run in group['runs'].values()}
        if set(observed) != set(expected_by_id):
            raise ValueError('Missing or unexpected generator self-evaluation results relative to the declared plan.')
        for gid, (scope, run) in observed.items():
            expected = expected_by_id[gid]
            declared = (expected.get('condition', 'Reference'), expected['guiding_classifier'], expected['target'])
            if scope != declared or run['trial'] != expected['trial'] or run['report_repeat'] != expected['report_repeat']:
                raise ValueError(f'Repeat metadata differs from the declared generator plan: {gid}')
    return normalized, groups

def repeat_mapping(group):
    return [dict(trial=run['trial'], report_repeat=run['report_repeat'],
                 report_repeat_source=run['report_repeat_source'])
            for _, run in sorted(group['runs'].items())]

def figure9_metrics(groups):
    """Average image-specific run maxima/means/minima (not extrema of run means)."""
    result = []
    for (condition, guide, target), group in sorted(groups.items()):
        if condition != 'Reference':
            continue
        per_image = []
        for image_id in sorted(group['image_ids']):
            values = [run['images'][image_id] for run in group['runs'].values()]
            item = {}
            for name, field in [('reward', 'reward'), ('loss', 'native_loss')]:
                series = [r[field] for r in values]
                item.update({name+'_max': max(series), name+'_avg': st.mean(series), name+'_min': min(series)})
            item.update(mse_mean=st.mean(r['mse_normalized'] for r in values),
                        changed_pixels_mean=st.mean(r['changed_pixels'] for r in values),
                        changed_percent_mean=st.mean(r['changed_percent'] for r in values))
            per_image.append(item)
        row = dict(guiding_classifier=guide, target=target, target_name=CLASS_NAMES[target],
                   n_images=group['n_images'], n_runs=group['n_runs'], n_cases=len(group['rows']))
        row.update({key: st.mean(r[key] for r in per_image) for key in per_image[0]})
        mapping = repeat_mapping(group)
        row.update(paper_protocol_complete=group['n_images']==PAPER_IMAGES and group['n_runs']==PAPER_REFERENCE_RUNS,
                   trial_ids=json.dumps([m['trial'] for m in mapping]),
                   report_repeat_ids=json.dumps([m['report_repeat'] for m in mapping]),
                   repeat_mapping=json.dumps(mapping),
                   report_repeat_source='|'.join(sorted({m['report_repeat_source'] for m in mapping})))
        result.append(row)
    return result

def table4_ablation_overall(groups):
    """Pool all self-evaluation cases, retaining misses and weighting by case count."""
    pooled = defaultdict(dict)
    for (condition, guide, target), group in groups.items():
        pooled[(guide, condition)][target] = group
    result = []
    for (guide, condition), targets in sorted(pooled.items(), key=lambda item:(item[0][0],list(CONDITIONS).index(item[0][1]))):
        rows = [r for group in targets.values() for r in group['rows']]
        n = len(rows)
        hits = sum(r['target_hit'] for r in rows)
        expected_runs = PAPER_REFERENCE_RUNS if condition == 'Reference' else PAPER_ABLATION_RUNS
        same_images = len({frozenset(g['image_ids']) for g in targets.values()}) == 1
        complete = (set(targets) == PAPER_TARGETS and same_images and
                    all(g['n_images']==PAPER_IMAGES and g['n_runs']==expected_runs for g in targets.values()))
        result.append(dict(guiding_classifier=guide, condition=condition, n_targets=len(targets), n_cases=n,
            mean_reward=st.mean(r['reward'] for r in rows), target_class_hits=hits,
            target_class_hit_rate_percent=100*hits/n,
            mean_mse=st.mean(r['mse_normalized'] for r in rows),
            mean_changed_pixels=st.mean(r['changed_pixels'] for r in rows),
            mean_changed_percent=st.mean(r['changed_percent'] for r in rows),
            paper_protocol_complete=complete,
            n_images_min=min(g['n_images'] for g in targets.values()),
            n_images_max=max(g['n_images'] for g in targets.values()),
            n_runs_min=min(g['n_runs'] for g in targets.values()),
            n_runs_max=max(g['n_runs'] for g in targets.values()),
            repeat_mapping_by_target=json.dumps({str(t):repeat_mapping(g) for t,g in sorted(targets.items())})))
    return result

def figure9_outcome_distribution(groups, table4_rows):
    """Three disjoint outcome categories; no probability-0.5 decision rule."""
    pooled = defaultdict(list)
    for (condition, guide, _), group in groups.items():
        if condition == 'Reference':
            pooled[guide].extend(group['rows'])
    complete = {r['guiding_classifier']: r['paper_protocol_complete']
                for r in table4_rows if r['condition']=='Reference'}
    if pooled:
        guides = set(pooled)
        pooled['Overall'] = [r for rows in pooled.values() for r in rows]
        image_sets = {frozenset(g['image_ids']) for (c,_,_),g in groups.items() if c=='Reference'}
        complete['Overall'] = guides==set(ARCHITECTURES) and all(complete.values()) and len(image_sets)==1
    result = []
    for guide, rows in sorted(pooled.items()):
        n = len(rows)
        cap = sum(r['cap_achievement'] for r in rows)
        subcap = sum(r['target_hit'] and not r['cap_achievement'] for r in rows)
        miss = sum(not r['target_hit'] for r in rows)
        if cap+subcap+miss != n:
            raise ValueError('Figure 9E outcome categories do not partition the evaluation cases.')
        result.append(dict(guiding_classifier=guide, n_cases=n, cap_count=cap, cap_percent=100*cap/n,
            subcap_hit_count=subcap, subcap_hit_percent=100*subcap/n,
            target_miss_count=miss, target_miss_percent=100*miss/n,
            target_hit_rate_percent=100*(cap+subcap)/n, paper_protocol_complete=complete[guide]))
    return result

def build_paper_tables(rows, expected_generators=None, expected_image_ids=None):
    normalized, groups = validate_paper_records(rows, expected_generators, expected_image_ids)
    table4 = table4_ablation_overall(groups)
    tables = {
        'paper_figure9_metrics.csv': (figure9_metrics(groups), FIGURE9_FIELDS),
        'paper_table4_ablation_overall.csv': (table4, TABLE4_FIELDS),
        'paper_figure9_outcome_distribution.csv': (figure9_outcome_distribution(groups, table4), OUTCOME_FIELDS),
    }
    return normalized, tables
