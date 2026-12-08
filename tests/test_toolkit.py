"""Synthetic tests only; these are not paper performance measurements."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from torch import nn
from textile_cf.io import CONDITIONS, ARCHITECTURES, CHECKPOINT_CLASS_NAMES, load_config, write_json
from textile_cf.metrics import image_metrics, difference_mask, prediction_metrics
from textile_cf.preserved_training import pixel_from_255, apply_segmentation_actions_255
from textile_cf.ablation_components import build_module, SegNetRGBAction
from textile_cf.models import load_classifier
from textile_cf.pipeline import generate, evaluate
from textile_cf.reporting import summarize
from textile_cf.visualization import visualize

torch.set_num_threads(2)

class TinyGenerator(nn.Module):
    def __init__(self, **kwargs):
        super().__init__();self.layer=nn.Conv2d(3,9,1)
    def forward(self,x):
        return tuple(head.softmax(1) for head in self.layer(x).chunk(3,dim=1))

class TinyClassifier(nn.Module):
    def __init__(self, label=None):
        super().__init__();self.layer=nn.Linear(3,11);self.label=label
    def forward(self,x):
        result=self.layer(x.mean((-1,-2)))
        if self.label is not None:
            result=result*0;result[:,self.label]=8
        return result

class MetricTests(unittest.TestCase):
    def test_mask_strict_threshold_and_normalized_metric(self):
        original=pixel_from_255(torch.full((1,3,2,2),128.))
        rgb=torch.full((1,3,2,2),128.)
        rgb[0,0,0,0]=143;rgb[0,0,0,1]=144
        modified=pixel_from_255(rgb)
        mask=difference_mask(original,modified)
        self.assertEqual(mask.tolist(),[[[0,255],[0,0]]])
        metrics=image_metrics(original,modified)[0]
        self.assertEqual(metrics['changed_pixels'],2)
        self.assertEqual(metrics['changed_percent'],50)
        self.assertGreater(metrics['mse_normalized'],0)

    def test_argmax_not_half_threshold_and_reward_cap(self):
        original=np.array([1.]+[0.]*10,dtype=np.float32)
        modified=np.array([.06]*11,dtype=np.float32);modified[2]=.4
        result=prediction_metrics(original,modified,2,.1)
        self.assertEqual(result['target_hit'],1)
        self.assertEqual(result['cap_achievement'],0)
        modified=np.zeros(11,dtype=np.float32);modified[2]=1
        result=prediction_metrics(original,modified,2,.1)
        self.assertAlmostEqual(result['reward'],.99,places=6)
        self.assertEqual(result['target_probability'],1)
        self.assertAlmostEqual(result['reference_loss'],1-.99/2,places=6)

    def test_keep_action_and_zero_epsilon(self):
        original=pixel_from_255(torch.full((1,3,4,4),128.))
        head=torch.zeros(1,3,4,4);head[:,2]=1
        _,_,modified,_=apply_segmentation_actions_255(original,head,head,head,epsilon=0,change_threshold=5)
        self.assertTrue(torch.equal(original,modified))
        self.assertEqual(image_metrics(original,modified)[0]['changed_pixels'],0)

class ArchitectureTests(unittest.TestCase):
    def test_unet_and_segnet_shapes(self):
        from textile_cf.preserved_training import UNetRGBAction
        for cls in [UNetRGBAction,SegNetRGBAction]:
            net=cls().eval()
            with torch.inference_mode():
                outputs=net(torch.zeros(1,3,32,32))
            self.assertEqual(len(outputs),3)
            for out in outputs:
                self.assertEqual(tuple(out.shape),(1,3,32,32))
                self.assertTrue(torch.allclose(out.sum(1),torch.ones(1,32,32),atol=1e-6))
            del net

    def test_all_condition_patches_and_gradient(self):
        source=Path(__file__).resolve().parents[1]/'textile_cf/preserved_training.py'
        for name,condition in CONDITIONS.items():
            module,audit=build_module(source,'convnext_tiny',condition)
            self.assertEqual(len(audit['coefficient_sites']),2)
            self.assertEqual(audit['condition']['mse_lambda'],condition['mse_lambda'])
            module.TARGET_CLS=2
            generator=TinyGenerator()
            classifier=TinyClassifier().requires_grad_(False)
            images=pixel_from_255(torch.randint(0,256,(2,3,16,16)).float())
            loader=[(images,['synthetic_a','synthetic_b'])]
            optimizer=torch.optim.Adam(generator.parameters(),lr=1e-4)
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                result=module.train_one_epoch(generator,classifier,loader,optimizer,torch.device('cpu'),epsilon_train=0)
            self.assertTrue(np.isfinite(result).all())
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in generator.parameters()))

    def test_real_classifier_checkpoint_loaders(self):
        from torchvision import models
        with tempfile.TemporaryDirectory() as tmp:
            for name in ARCHITECTURES:
                net=getattr(models,name)(weights=None)
                if name=='resnet50':
                    net.fc=nn.Linear(net.fc.in_features,11)
                else:
                    index=2 if name=='convnext_tiny' else 1
                    net.classifier[index]=nn.Linear(net.classifier[index].in_features,11)
                checkpoint=Path(tmp)/'model.pth'
                torch.save(dict(model=net.state_dict(),class_names=CHECKPOINT_CLASS_NAMES,arch=name),checkpoint)
                loaded=load_classifier(dict(name=name,checkpoint=checkpoint),CHECKPOINT_CLASS_NAMES,'cpu')
                self.assertTrue(all(torch.equal(v,loaded.state_dict()[k]) for k,v in net.state_dict().items()))
                self.assertFalse(loaded.training)
                self.assertTrue(all(not p.requires_grad for p in loaded.parameters()))
                with self.assertRaises(ValueError):
                    load_classifier(dict(name=name,checkpoint=checkpoint),list(reversed(CHECKPOINT_CLASS_NAMES)),'cpu')
                del net,loaded

class PipelineTests(unittest.TestCase):
    def test_complete_pipeline_and_failure_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            images=[]
            for i in range(2):
                path=root/f'image{i}.png';Image.fromarray(np.full((224,224,3),80+i*30,dtype=np.uint8)).save(path)
                images.append(dict(id=f'image{i}',path=str(path)))
            dummy=root/'synthetic_weight.txt';dummy.write_text('Synthetic test stub, not a checkpoint.')
            generators=[dict(id=f'g{i}',guiding_classifier=name,target=10,trial=1,architecture='unet',condition='Reference',checkpoint=str(dummy)) for i,name in enumerate(ARCHITECTURES)]
            config=dict(images=images,generators=generators,device='cpu',batch_size=2,save_examples=True,
                        _config_sha256='synthetic-test',checkpoint_class_names=CHECKPOINT_CLASS_NAMES,
                        classifiers=[dict(name=name,checkpoint=str(dummy)) for name in ARCHITECTURES])
            output=root/'run'
            with patch('textile_cf.pipeline.load_generator',side_effect=lambda *args:TinyGenerator().eval()), patch('textile_cf.pipeline.load_classifier',side_effect=lambda item,*args:TinyClassifier([10,0,7][ARCHITECTURES.index(item['name'])]).eval()):
                self.assertEqual(generate(config,output),6)
                self.assertEqual(evaluate(config,output),18)
                with self.assertRaises(FileExistsError):generate(config,output)
            summarize(output);visualize(output)
            with (output/'tables/failure_summary.csv').open(encoding='utf-8-sig') as f:
                failures=list(csv.DictReader(f))
            self.assertEqual(sum(int(r['cross_predictions']) for r in failures),12)
            self.assertEqual(sum(int(r['target_misses']) for r in failures),8)
            self.assertEqual(sum(int(r['normal']) for r in failures),4)
            self.assertEqual(sum(int(r['other_defect']) for r in failures),4)
            with (output/'tables/ablation_by_class.csv').open(encoding='utf-8-sig') as f:
                ablation=list(csv.DictReader(f))
            self.assertTrue(all(r['mse_normalized_sample_std']=='' for r in ablation))
            self.assertEqual(len(list((output/'figures').rglob('*.svg'))),4)
            self.assertEqual(len(list((output/'examples').rglob('difference_mask.png'))),6)
            # Tampering must not silently enter a regenerated summary.
            with (output/'predictions.jsonl').open('a') as f:f.write('{}\n')
            with self.assertRaises(ValueError):summarize(output)

    def test_config_relative_paths_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'images.csv').write_text('id,path\none,image.png\n')
            config=dict(classifiers=[dict(name=n,checkpoint=n+'.pth') for n in ARCHITECTURES],images_csv='images.csv')
            write_json(root/'config.json',config)
            loaded=load_config(root/'config.json')
            self.assertEqual(loaded['images'][0]['path'],str((root/'image.png').resolve()))
            (root/'images.csv').write_text('id,path\none,image.png\none,image2.png\n')
            with self.assertRaises(ValueError):load_config(root/'config.json')

if __name__=='__main__':unittest.main()
