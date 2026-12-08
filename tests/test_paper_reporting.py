"""Synthetic checks for STEP 02; no study images, weights or outcome totals."""
import copy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image

from textile_cf.io import (ARCHITECTURES, CONDITIONS, CHECKPOINT_CLASS_NAMES,
                           load_config, normalize_generator_repeats, repeat_metadata,
                           read_jsonl, read_json, write_json, sha256)
from textile_cf.paper_reporting import (build_paper_tables, FIGURE9_FIELDS,
                                        TABLE4_FIELDS, OUTCOME_FIELDS)
from textile_cf.pipeline import generate, evaluate
from textile_cf.reporting import summarize
from test_toolkit import TinyGenerator, TinyClassifier

def record(image='a', trial=1, target=2, guide='convnext_tiny', condition='Reference',
           outcome='cap', reward=None, mse=0.0, changed=10, report=None):
    """A coherent eleven-class probability fixture with controllable reward."""
    original = [0.0]*11; original[0] = 1.0
    if reward is not None:
        modified = [(1-reward)/10]*11; modified[target] = reward
    elif outcome == 'cap':
        modified = [0.0]*11; modified[target] = 1.0
    elif outcome == 'subcap':
        modified = [.06]*11; modified[target] = .4
    else:
        modified = [0.0]*11; modified[0] = .99; modified[target] = .01
    predicted = max(range(11), key=lambda i:modified[i])
    reward = min(modified[target],.99)
    gid = f'{condition}_{guide}_{target}_{trial}'
    row = dict(case_id=f'{gid}__{image}', generator_id=gid, image_id=image,
               guiding_classifier=guide, evaluation_classifier=guide, self_evaluation=True,
               condition=condition, target=target, trial=trial,
               mse_normalized=mse, changed_pixels=changed, changed_percent=changed/50176*100,
               original_pred_class=0, predicted_class=predicted, target_hit=int(predicted==target),
               cap_achievement=int(modified[target]>=.99), original_target_probability=0.0,
               target_probability=modified[target], reward=reward,
               native_loss=1-reward/(1+CONDITIONS[condition]['mse_lambda']*mse),
               reference_loss=1-reward/(1+10*mse),
               original_probabilities=original, modified_probabilities=modified)
    if report is not None:
        row['report_repeat'] = report
    return row

def grid(images=('a','b'), trials=(1,2), **kwargs):
    return [record(image=image,trial=trial,**kwargs) for trial in trials for image in images]

def paper_rows(records, filename):
    return build_paper_tables(records)[1][filename][0]

def save_predictions(folder, rows, **metadata):
    path=folder/'predictions.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    write_json(folder/'evaluation.json',dict(status='complete',predictions=len(rows),
                predictions_sha256=sha256(path),**metadata))

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

class Figure9MetricTests(unittest.TestCase):
    def test_image_extrema_differ_from_extrema_of_generator_means(self):
        rows=[record('a',1,reward=.9,changed=10), record('b',1,reward=.1,changed=20),
              record('a',2,reward=.2,changed=30), record('b',2,reward=.8,changed=40)]
        # Deliberately distinct field verifies that the paper uses native_loss.
        for r in rows:r['reference_loss']=123.0
        result=paper_rows(rows,'paper_figure9_metrics.csv')[0]
        self.assertAlmostEqual(result['reward_max'],.85)
        self.assertAlmostEqual(result['reward_avg'],.5)
        self.assertAlmostEqual(result['reward_min'],.15)
        self.assertAlmostEqual(result['loss_max'],.85)
        self.assertAlmostEqual(result['loss_avg'],.5)
        self.assertAlmostEqual(result['loss_min'],.15)
        self.assertEqual((result['n_images'],result['n_runs'],result['n_cases']),(2,2,4))
        self.assertEqual(result['changed_pixels_mean'],25)
        self.assertAlmostEqual(result['changed_percent_mean'],25/50176*100)
        self.assertFalse(result['paper_protocol_complete'])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);save_predictions(folder,rows);summarize(folder)
            legacy=read_csv(folder/'tables/ablation_by_class.csv')[0]
            self.assertAlmostEqual(float(legacy['reward_max']),.5)
            self.assertAlmostEqual(float(legacy['reward_min']),.5)
            self.assertAlmostEqual(float(legacy['native_loss_max']),.5)
            run_rows=read_csv(folder/'tables/generator_metrics.csv')
            self.assertEqual([float(r['reward']) for r in run_rows],[.5,.5])

    def test_mse_and_pixels_are_means_over_runs_then_images(self):
        rows=grid()
        for r,m,c in zip(rows,[.1,.2,.3,.4],[100,200,300,400]):
            r['mse_normalized']=m;r['changed_pixels']=c;r['changed_percent']=c/50176*100
        result=paper_rows(rows,'paper_figure9_metrics.csv')[0]
        self.assertAlmostEqual(result['mse_mean'],.25)
        self.assertAlmostEqual(result['changed_pixels_mean'],250)
        self.assertAlmostEqual(result['changed_percent_mean'],250/50176*100)

    def test_no_reference_produces_headers_without_fabricated_rows(self):
        rows=[record(condition='A1')]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);save_predictions(folder,rows);summarize(folder)
            for filename,fields in [('paper_figure9_metrics.csv',FIGURE9_FIELDS),
                                    ('paper_figure9_outcome_distribution.csv',OUTCOME_FIELDS)]:
                with (folder/'tables'/filename).open(encoding='utf-8-sig') as stream:
                    reader=csv.DictReader(stream)
                    self.assertEqual(reader.fieldnames,fields);self.assertEqual(list(reader),[])

class Table4AndOutcomeTests(unittest.TestCase):
    def test_case_weighted_table4_includes_target_misses(self):
        rows=[record('a',target=1,condition='A1',reward=.9,mse=.1,changed=10),
              record('b',target=1,condition='A1',outcome='miss',mse=.2,changed=20),
              record('c',target=1,condition='A1',reward=.3,mse=.3,changed=30),
              record('d',target=2,condition='A1',reward=.8,mse=.8,changed=80)]
        result=paper_rows(rows,'paper_table4_ablation_overall.csv')[0]
        self.assertEqual((result['n_targets'],result['n_cases']),(2,4))
        self.assertEqual(result['target_class_hits'],3)
        self.assertEqual(result['target_class_hit_rate_percent'],75)
        self.assertAlmostEqual(result['mean_reward'],(.9+.01+.3+.8)/4)
        self.assertAlmostEqual(result['mean_mse'],.35)
        self.assertAlmostEqual(result['mean_changed_pixels'],35)
        self.assertFalse(result['paper_protocol_complete'])

    def test_self_only_and_three_disjoint_outcomes(self):
        rows=[record('cap',outcome='cap'), record('sub',outcome='subcap'), record('miss',outcome='miss')]
        cross=copy.deepcopy(rows[0]);cross['evaluation_classifier']='resnet50';cross['self_evaluation']=False
        rows.append(cross)
        # A1 is included only in Table 4, not Figure 9.
        rows.append(record('ablation',condition='A1'))
        rows.append(record('eff',guide='efficientnet_v2_s',outcome='miss'))
        tables=build_paper_tables(rows)[1]
        self.assertEqual(len(tables['paper_figure9_metrics.csv'][0]),2)
        distribution={r['guiding_classifier']:r for r in tables['paper_figure9_outcome_distribution.csv'][0]}
        c=distribution['convnext_tiny']
        self.assertEqual((c['cap_count'],c['subcap_hit_count'],c['target_miss_count']),(1,1,1))
        self.assertAlmostEqual(c['target_hit_rate_percent'],200/3)
        overall=distribution['Overall']
        self.assertEqual(overall['n_cases'],4)
        self.assertEqual((overall['cap_count'],overall['subcap_hit_count'],overall['target_miss_count']),(1,1,2))
        self.assertEqual(overall['target_hit_rate_percent'],50)
        self.assertAlmostEqual(overall['cap_percent']+overall['subcap_hit_percent']+overall['target_miss_percent'],100)
        self.assertTrue(all(not r['paper_protocol_complete'] for r in distribution.values()))

    def test_invalid_self_flag_and_overlapping_outcomes_rejected(self):
        r=record();r['self_evaluation']=False
        with self.assertRaisesRegex(ValueError,'self_evaluation'):build_paper_tables([r])
        r=record(outcome='miss');r['cap_achievement']=1
        with self.assertRaisesRegex(ValueError,'Cap achievement'):build_paper_tables([r])

    def test_full_synthetic_protocol_produces_fifteen_rows(self):
        images=[f'synthetic_{i}' for i in range(143)]
        rows=[]
        for guide in ARCHITECTURES:
            for condition in CONDITIONS:
                for target in range(1,11):
                    trials=range(1,6) if condition=='Reference' else [1]
                    rows.extend(grid(images=images,trials=trials,guide=guide,condition=condition,target=target))
        tables=build_paper_tables(rows)[1]
        table4=tables['paper_table4_ablation_overall.csv'][0]
        self.assertEqual(len(table4),15)
        self.assertTrue(all(r['paper_protocol_complete'] for r in table4))
        self.assertTrue(all(r['n_cases']==(7150 if r['condition']=='Reference' else 1430) for r in table4))
        self.assertEqual(len(tables['paper_figure9_metrics.csv'][0]),30)
        self.assertTrue(all(r['paper_protocol_complete'] for r in tables['paper_figure9_metrics.csv'][0]))
        outcomes=tables['paper_figure9_outcome_distribution.csv'][0]
        self.assertEqual(len(outcomes),4)
        self.assertTrue(all(r['paper_protocol_complete'] for r in outcomes))
        overall=next(r for r in outcomes if r['guiding_classifier']=='Overall')
        self.assertEqual(overall['n_cases'],21450)
        self.assertEqual(overall['cap_count'],21450)  # synthetic fixture, not a paper result

    def test_completeness_is_scoped_and_checks_shape_not_just_case_total(self):
        complete_class=grid(images=[f'i{i}' for i in range(143)],trials=range(1,6))
        tables=build_paper_tables(complete_class)[1]
        self.assertTrue(tables['paper_figure9_metrics.csv'][0][0]['paper_protocol_complete'])
        self.assertFalse(tables['paper_table4_ablation_overall.csv'][0][0]['paper_protocol_complete'])
        self.assertTrue(all(not r['paper_protocol_complete'] for r in tables['paper_figure9_outcome_distribution.csv'][0]))
        wrong_shape=grid(images=[f'i{i}' for i in range(715)],trials=[1])
        self.assertFalse(paper_rows(wrong_shape,'paper_figure9_metrics.csv')[0]['paper_protocol_complete'])
        # Same count as a Table 4 Reference row but wrong run/image dimensions.
        wrong_table=[r for target in range(1,11) for r in grid(images=[f'i{i}' for i in range(715)],trials=[1],target=target)]
        result=paper_rows(wrong_table,'paper_table4_ablation_overall.csv')[0]
        self.assertEqual(result['n_cases'],7150);self.assertFalse(result['paper_protocol_complete'])

    def test_different_image_sets_across_targets_not_complete(self):
        rows=[r for target in range(1,11)
              for r in grid(images=[f't{target}_i{i}' for i in range(143)],trials=[1],condition='A1',target=target)]
        result=paper_rows(rows,'paper_table4_ablation_overall.csv')[0]
        self.assertEqual(result['n_cases'],1430);self.assertFalse(result['paper_protocol_complete'])

class RepeatAndAlignmentTests(unittest.TestCase):
    def test_historical_mapping_and_new_resnet_fallback(self):
        config_path=Path(__file__).resolve().parents[1]/'configs/paper_reference.json'
        raw=read_json(config_path);normalized=normalize_generator_repeats(raw['generators'])
        for before,after in zip(raw['generators'],normalized):
            for field in ['id','checkpoint','sha256','trial']:
                self.assertEqual(before[field],after[field])
            if after['guiding_classifier']=='resnet50':
                self.assertEqual(after['report_repeat'],after['trial']-1)
        rows=[record(trial=trial,guide='resnet50',report=trial-1) for trial in range(2,7)]
        r=paper_rows(rows,'paper_figure9_metrics.csv')[0]
        self.assertEqual(json.loads(r['trial_ids']),[2,3,4,5,6])
        self.assertEqual(json.loads(r['report_repeat_ids']),[1,2,3,4,5])
        legacy=[record(trial=trial,guide='resnet50') for trial in range(2,7)]
        r=paper_rows(legacy,'paper_figure9_metrics.csv')[0]
        self.assertEqual(json.loads(r['report_repeat_ids']),[2,3,4,5,6])
        self.assertEqual(r['report_repeat_source'],'trial_fallback')
        self.assertEqual(repeat_metadata({'trial':1})['report_repeat'],1)

    def test_duplicate_trial_or_report_in_config_rejected(self):
        g=dict(id='one',guiding_classifier='resnet50',target=2,condition='Reference',trial=2,report_repeat=1)
        for second in [dict(g,id='two',trial=3),dict(g,id='two',report_repeat=2)]:
            with self.assertRaises(ValueError):normalize_generator_repeats([g,second])
        for bad in [None,0,-1,1.5,True,'1']:
            with self.assertRaises(ValueError):repeat_metadata({'trial':1,'report_repeat':bad})

    def test_config_defaults_and_explicit_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json'
            g=dict(id='g',guiding_classifier='resnet50',target=2,checkpoint='g.pth')
            config=dict(classifiers=[dict(name=n,checkpoint=n+'.pth') for n in ARCHITECTURES],generators=[g])
            write_json(path,config)
            result=load_config(path)['generators'][0]
            self.assertEqual((result['trial'],result['report_repeat'],result['report_repeat_source']),(1,1,'trial_fallback'))
            g.update(trial=2,report_repeat=1);write_json(path,config)
            result=load_config(path)['generators'][0]
            self.assertEqual((result['trial'],result['report_repeat'],result['report_repeat_source']),(2,1,'explicit'))
            config['generators'].append(dict(g,id='other',trial=3));write_json(path,config)
            with self.assertRaisesRegex(ValueError,'report_repeat'):load_config(path)

    def test_duplicate_image_with_different_case_id_rejected(self):
        rows=grid();duplicate=dict(rows[0],case_id='different_case_id');rows.append(duplicate)
        with self.assertRaisesRegex(ValueError,'Duplicate image'):build_paper_tables(rows)

    def test_duplicate_report_repeat_in_records_rejected(self):
        rows=[record(trial=2,report=1),record(trial=3,report=1)]
        with self.assertRaisesRegex(ValueError,'Duplicate report_repeat'):build_paper_tables(rows)

    def test_missing_image_and_unequal_repeat_sets_rejected(self):
        rows=grid();rows.pop()
        with self.assertRaisesRegex(ValueError,'image sets'):build_paper_tables(rows)
        rows=grid();rows[-1]['image_id']='different'
        with self.assertRaisesRegex(ValueError,'image sets'):build_paper_tables(rows)

    def test_missing_whole_run_or_whole_image_against_manifest(self):
        rows=grid()
        declared=[dict(id=f'Reference_convnext_tiny_2_{t}',condition='Reference',guiding_classifier='convnext_tiny',target=2,trial=t) for t in [1,2,3]]
        with self.assertRaisesRegex(ValueError,'declared plan'):
            build_paper_tables(rows,expected_generators=declared)
        with self.assertRaisesRegex(ValueError,'declared evaluation set'):
            build_paper_tables(rows,expected_image_ids=['a','b','c'])
        # With no historical manifest, a smaller rectangular grid remains usable.
        r=paper_rows(rows,'paper_figure9_metrics.csv')[0]
        self.assertFalse(r['paper_protocol_complete'])

    def test_rejection_occurs_before_tables_directory_is_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);rows=grid();rows.pop();save_predictions(folder,rows)
            with self.assertRaises(ValueError):summarize(folder)
            self.assertFalse((folder/'tables').exists())

class RepeatPipelineTests(unittest.TestCase):
    def _exercise(self, legacy=False):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            image=folder/'image.png';Image.fromarray(np.full((224,224,3),100,dtype=np.uint8)).save(image)
            weight=folder/'synthetic.txt';weight.write_text('test stub')
            config=dict(images=[dict(id='a',path=str(image))],device='cpu',batch_size=1,
                save_examples=False,_config_sha256='synthetic',checkpoint_class_names=CHECKPOINT_CLASS_NAMES,
                classifiers=[dict(name=name,checkpoint=str(weight)) for name in ARCHITECTURES],
                generators=[dict(id='resnet_example',guiding_classifier='resnet50',target=2,trial=2,report_repeat=1,
                                 architecture='unet',condition='Reference',checkpoint=str(weight))])
            output=folder/'run'
            with patch('textile_cf.pipeline.load_generator',side_effect=lambda *a:TinyGenerator().eval()), patch('textile_cf.pipeline.load_classifier',side_effect=lambda *a:TinyClassifier(2).eval()):
                generate(config,output)
                cases=list(read_jsonl(output/'cases.jsonl'))
                self.assertEqual((cases[0]['trial'],cases[0]['report_repeat']),(2,1))
                if legacy:
                    for case in cases:
                        case.pop('report_repeat');case.pop('report_repeat_source')
                    (output/'cases.jsonl').write_text(''.join(json.dumps(c)+'\n' for c in cases),encoding='utf-8')
                    manifest=read_json(output/'generation.json')
                    manifest.pop('experiment_generators');manifest.pop('expected_image_ids')
                    manifest['cases_sha256']=sha256(output/'cases.jsonl')
                    write_json(output/'generation.json',manifest)
                evaluate(config,output)
            expected_repeat=2 if legacy else 1
            predictions=list(read_jsonl(output/'predictions.jsonl'))
            self.assertTrue(all(r['trial']==2 and r['report_repeat']==expected_repeat for r in predictions))
            summarize(output)
            for name in ['generator_metrics.csv','case_predictions.csv']:
                rows=read_csv(output/'tables'/name)
                self.assertTrue(all(r['trial']=='2' and r['report_repeat']==str(expected_repeat) for r in rows))
            paper=read_csv(output/'tables/paper_figure9_metrics.csv')[0]
            self.assertEqual(json.loads(paper['trial_ids']),[2])
            self.assertEqual(json.loads(paper['report_repeat_ids']),[expected_repeat])

    def test_report_repeat_propagates_without_changing_trial(self):
        self._exercise()

    def test_legacy_generation_uses_trial_without_invented_mapping(self):
        self._exercise(legacy=True)

    def test_legacy_predictions_with_no_repeat_field_still_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);save_predictions(folder,grid(trials=(2,3),guide='resnet50'))
            summarize(folder)
            rows=read_csv(folder/'tables/generator_metrics.csv')
            self.assertEqual([r['trial'] for r in rows],['2','3'])
            self.assertEqual([r['report_repeat'] for r in rows],['2','3'])
            self.assertTrue(all(r['report_repeat_source']=='trial_fallback' for r in rows))
            self.assertTrue((folder/'tables/cross_by_class.csv').exists())
            self.assertTrue((folder/'tables/failure_summary.csv').exists())

if __name__=='__main__':unittest.main()
