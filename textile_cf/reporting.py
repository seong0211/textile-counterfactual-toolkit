"""Complete-case denominators, failure classes and run-level ablation summaries."""
from collections import defaultdict
from pathlib import Path
import statistics as st
from .io import CLASS_NAMES, read_json, read_jsonl, write_json, write_csv, sha256
from .paper_reporting import build_paper_tables

def summarize(output):
    output = Path(output)
    evaluation = read_json(output/'evaluation.json')
    if evaluation['status'] != 'complete' or sha256(output/'predictions.jsonl') != evaluation['predictions_sha256']:
        raise ValueError('Incomplete or changed evaluation results.')
    rows = list(read_jsonl(output/'predictions.jsonl'))
    keys = [(r['case_id'], r['evaluation_classifier']) for r in rows]
    if len(rows) != evaluation['predictions'] or len(set(keys)) != len(keys):
        raise ValueError('Missing or duplicate predictions.')
    # Validate alignment before creating tables; legacy records use trial fallback.
    rows, paper_tables = build_paper_tables(rows, evaluation.get('experiment_generators'),
                                          evaluation.get('expected_image_ids'))
    groups = defaultdict(list)
    overall = defaultdict(list)
    failures = defaultdict(list)
    runs = defaultdict(list)
    for r in rows:
        key = (r['condition'], r['guiding_classifier'], r['evaluation_classifier'])
        groups[key+(r['target'],)].append(r)
        overall[key].append(r)
        if not r['self_evaluation']:
            failures[(r['condition'], r['evaluation_classifier'])].append(r)
        else:
            runs[(r['condition'], r['guiding_classifier'], r['target'], r['trial'], r['generator_id'])].append(r)
    dest = output/'tables'
    dest.mkdir(exist_ok=False)
    def rates(grouped, by_class):
        result = []
        for key, values in sorted(grouped.items()):
            n = len(values); hits = sum(r['target_hit'] for r in values)
            row = dict(condition=key[0], guiding_classifier=key[1], evaluation_classifier=key[2])
            if by_class:
                row.update(target=key[3], target_name=CLASS_NAMES[key[3]])
            row.update(n=n, target_hits=hits, target_rate_percent=100*hits/n)
            result.append(row)
        return result
    write_csv(dest/'cross_by_class.csv', rates(groups, True))
    write_csv(dest/'cross_overall.csv', rates(overall, False))
    failure_summary, failure_classes = [], []
    for (condition, evaluator), values in sorted(failures.items()):
        failed = [r for r in values if not r['target_hit']]
        normal = sum(r['predicted_class'] == 0 for r in failed)
        n = len(failed); other = n - normal
        failure_summary.append(dict(condition=condition, evaluation_classifier=evaluator,
            cross_predictions=len(values), target_misses=n, normal=normal, other_defect=other,
            normal_percent_of_misses=100*normal/n if n else None,
            other_percent_of_misses=100*other/n if n else None))
        for cls in range(11):
            count = sum(r['predicted_class'] == cls for r in failed)
            failure_classes.append(dict(condition=condition, evaluation_classifier=evaluator,
                predicted_class=cls, class_name=CLASS_NAMES[cls], count=count,
                percent_of_misses=100*count/n if n else None,
                percent_of_other_defects=100*count/other if cls and other else None))
    write_csv(dest/'failure_summary.csv', failure_summary)
    write_csv(dest/'failure_class_distribution.csv', failure_classes)
    metrics = ['target_hit','cap_achievement','target_probability','reward','mse_normalized',
               'changed_pixels','changed_percent','native_loss','reference_loss']
    run_rows = []
    for key, values in sorted(runs.items()):
        r = dict(condition=key[0], guiding_classifier=key[1], target=key[2],
                 target_name=CLASS_NAMES[key[2]], trial=key[3], generator_id=key[4], n=len(values))
        r.update({m:st.mean(v[m] for v in values) for m in metrics})
        r.update(report_repeat=values[0]['report_repeat'], report_repeat_source=values[0]['report_repeat_source'])
        run_rows.append(r)
    write_csv(dest/'generator_metrics.csv', run_rows)
    repeated = defaultdict(list)
    for r in run_rows:
        repeated[(r['condition'],r['guiding_classifier'],r['target'])].append(r)
    aggregate = []
    for key, values in sorted(repeated.items()):
        r = dict(condition=key[0],guiding_classifier=key[1],target=key[2],
                 target_name=CLASS_NAMES[key[2]],n_runs=len(values))
        for m in metrics:
            vals = [v[m] for v in values]
            r.update({f'{m}_mean':st.mean(vals), f'{m}_min':min(vals), f'{m}_max':max(vals),
                      f'{m}_sample_std':st.stdev(vals) if len(vals)>1 else None})
        aggregate.append(r)
    write_csv(dest/'ablation_by_class.csv', aggregate)
    flat = []
    for row in rows:
        r = {k:v for k,v in row.items() if k not in ['original_probabilities','modified_probabilities']}
        for domain in ['original','modified']:
            r.update({f'{domain}_p_{i}':p for i,p in enumerate(row[f'{domain}_probabilities'])})
        flat.append(r)
    write_csv(dest/'case_predictions.csv', flat)
    for filename, (paper_rows, fields) in paper_tables.items():
        write_csv(dest/filename, paper_rows, fields)
    write_json(dest/'definitions.json', dict(
        target_hit='argmax(modified probabilities) == target, without success filtering',
        failure_scope='off-diagonal evaluations only; predicted class is not the target',
        other_defect='any non-Normal, non-target prediction',
        class_probabilities='uncapped; reward alone caps target probability at 0.99',
        changed_pixels='any normalized channel absolute difference > 0.01',
        display_mask='max rounded 8-bit RGB absolute difference > 15',
        ablation_statistics='mean/min/max/sample SD across generator-level means; SD absent for a single run',
        paper_figure9_statistics='Reference self-evaluation only; mean across images of per-image run max/avg/min; loss uses native_loss',
        paper_table4_statistics='all self-evaluation cases pooled by guide and condition; no target-hit filtering',
        paper_figure9_outcomes='Reference self-evaluation only; disjoint cap, subcap target-hit, and target-miss counts',
        report_repeat='explicit report label if recorded, else unchanged trial with trial_fallback; no inferred historical mapping',
        paper_protocol_complete='row-scoped design check, not historical data/weight identity or proof that all experiment groups are present',
        repeat_validation_scope='declared generators/images plus observed grid' if evaluation.get('experiment_generators') is not None else 'observed generator grid; declared images also checked when available; unrecorded entire runs cannot be inferred',
        class_names=CLASS_NAMES))
    return dest
