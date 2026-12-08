"""Small offline checks for the optional synthetic demonstration."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from textile_cf import pipeline
from textile_cf.io import ARCHITECTURES, read_jsonl, sha256
from textile_cf.preserved_training import pixel_from_255

spec = importlib.util.spec_from_file_location('synthetic_demo_script',
        Path(__file__).resolve().parents[1]/'scripts/run_demo.py')
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class DemoTests(unittest.TestCase):
    def test_models_respond_to_pixels_and_emit_local_actions(self):
        original = pixel_from_255(torch.full((1, 3, 224, 224), 128.))
        # Direct input intervention, without generation/evaluation metadata.
        rgb = torch.full((1, 3, 224, 224), 128.)
        rgb[:, :, demo.regions()[0]] -= 70
        darkened = pixel_from_255(rgb)
        responses = []
        for name in ARCHITECTURES:
            model = demo.DemoClassifier(name)
            before, after = model(original).softmax(1), model(darkened).softmax(1)
            self.assertGreater(float((after-before).abs().max()), .01)
            responses.append(after)
            heads = demo.DemoGenerator(name)(original)
            for head in heads:
                self.assertTrue(torch.allclose(head.sum(1), torch.ones(1, 224, 224)))
                self.assertTrue(torch.isfinite(head).all())
        self.assertFalse(torch.allclose(responses[0], responses[1]))
        self.assertFalse(torch.allclose(responses[0], responses[2]))

    def test_offline_pipeline_counts_masks_and_no_overwrite(self):
        loaders = pipeline.load_generator, pipeline.load_classifier
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'demo'
            with patch('socket.socket.connect', side_effect=AssertionError('Network is forbidden')) as network, \
                 patch('socket.create_connection', side_effect=AssertionError('Network is forbidden')) as connection, \
                 patch('socket.getaddrinfo', side_effect=AssertionError('Network is forbidden')) as dns:
                result = demo.run_demo(root)
            network.assert_not_called(); connection.assert_not_called(); dns.assert_not_called()
            self.assertEqual((pipeline.load_generator, pipeline.load_classifier), loaders)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['validation']['evaluations'], 18)
            self.assertFalse(result['validation']['paper_protocol_complete'])
            self.assertEqual(len(list((root/'results/tables').glob('*.csv'))), 10)
            self.assertEqual(len(list((root/'results/figures').rglob('*.svg'))), 4)
            self.assertTrue((root/'synthetic_demo_comparison.png').is_file())
            for path in (root/'inputs').glob('*.png'):
                with Image.open(path) as im:
                    self.assertEqual(im.size, (224, 224)); self.assertEqual(im.mode, 'RGB')
            masks = list((root/'results/examples').rglob('difference_mask.png'))
            self.assertEqual(len(masks), 6)
            for path in masks:
                with Image.open(path) as im:
                    self.assertEqual(set(np.unique(np.array(im))), {0, 255})
            rows = list(read_jsonl(root/'results/predictions.jsonl'))
            self.assertEqual(sum(r['self_evaluation'] for r in rows), 6)
            previous = {str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()}
            with self.assertRaises(FileExistsError):
                demo.run_demo(root)
            self.assertEqual(previous, {str(p.relative_to(root)):sha256(p) for p in root.rglob('*') if p.is_file()})


if __name__ == '__main__':
    unittest.main()
