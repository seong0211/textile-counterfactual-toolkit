"""Offline synthetic demonstration, not a textile-defect performance experiment.

Run from the extracted source directory after installing the package:
    python scripts/run_demo.py --output runs/demo_01
The deterministic, untrained models below are demonstration substitutes only.
"""
import argparse
import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

from textile_cf import pipeline, reporting, visualization
from textile_cf.io import ARCHITECTURES, CLASS_NAMES, load_config, read_jsonl, write_json
from textile_cf.preserved_training import IMAGENET_MEAN, IMAGENET_STD

TARGET = 10  # Existing class identifier only; no physical defect ground truth.
SEED = 42
NOTICE = ('Synthetic Demo - untrained rule-based substitutes, NOT the paper models. '
          'Class names are identifiers, not evidence of physical textile defects. '
          'These outputs are not research performance results.')
MODEL_INFO = {
    'convnext_tiny': dict(alias='Demo C', modification='Dark repeated seam marks',
                         response='Local dark contrast, with weaker red contrast sensitivity'),
    'resnet50': dict(alias='Demo R', modification='Local blue horizontal band',
                    response='Local blue contrast; dark/red contrast maps to another class'),
    'efficientnet_v2_s': dict(alias='Demo E', modification='Red parallel seam lines',
                             response='Local red contrast and dark contrast'),
}


def regions(device='cpu'):
    """Fixed demonstration regions, independent of the assigned classifier name."""
    y, x = torch.meshgrid(torch.arange(224, device=device),
                          torch.arange(224, device=device), indexing='ij')
    span = (x >= 32) & (x < 192)
    dark = span & (((y >= 96) & (y < 102)) | ((y >= 121) & (y < 127))) & ((x % 16) < 10)
    red = span & (((y >= 96) & (y < 99)) | ((y >= 125) & (y < 128)))
    blue = (x >= 50) & (x < 176) & (y >= 135) & (y < 143)
    context = span & (y >= 65) & (y < 90)
    return dark, blue, red, context


class DemoGenerator(nn.Module):
    """Fixed local RGB actions, not U-Net, SegNet or a trained generator."""
    def __init__(self, guide):
        super().__init__()
        self.style = ARCHITECTURES.index(guide)

    def forward(self, x):
        if x.shape[1:] != (3, 224, 224):
            raise ValueError('Demo models require 224x224 RGB inputs.')
        mask = regions(x.device)[self.style]
        offsets = [(-70., -70., -70.), (0., 0., 90.), (85., 0., 0.)][self.style]
        heads = []
        for offset in offsets:
            head = x.new_zeros((len(x), 3, 224, 224))
            head[:, 2] = 1  # Keep outside the selected region.
            if offset:
                # Existing action mapper uses (increase - decrease) * 255.
                score = offset / 255.
                head[:, 0, mask] = (1 - score) / 2
                head[:, 1, mask] = (1 + score) / 2
                head[:, 2, mask] = 0
            heads.append(head)
        return tuple(heads)


class DemoClassifier(nn.Module):
    """Continuous image-dependent contrast logits; no hard-coded predictions."""
    def __init__(self, name):
        super().__init__()
        self.style = ARCHITECTURES.index(name)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        rgb = (x * self.std + self.mean) * 255  # Preserve continuous input values.
        dark, blue, red, context = regions(x.device)
        background = rgb[:, :, context].mean(-1)
        d = (background.mean(1) - rgb[:, :, dark].mean((1, 2))) / 60
        r = rgb[:, :, red].mean(-1) - background
        b = rgb[:, :, blue].mean(-1) - background
        red_contrast = (r[:, 0] - r[:, 1]) / 75
        blue_contrast = (b[:, 2] - b[:, 0]) / 75
        if self.style == 0:
            target_signal, other_signal = d + .35 * red_contrast, blue_contrast
        elif self.style == 1:
            target_signal, other_signal = blue_contrast, .7 * d + .9 * red_contrast
        else:
            target_signal, other_signal = .65 * d + red_contrast, .6 * blue_contrast
        logits = x.new_full((len(x), 11), -4.)
        logits[:, 0] = 2.
        logits[:, TARGET] = 8 * (target_signal - .25)
        logits[:, 7] = 8 * (other_signal - .3)
        return logits


def make_images(folder):
    """Procedural weave, thread and stitch marks; no external image assets."""
    rng = np.random.default_rng(SEED)
    y, x = np.mgrid[:224, :224]
    palettes = [(151, 137, 112), (102, 131, 140)]
    for i, palette in enumerate(palettes):
        weave = 5 * np.sin(x * np.pi / 2) + 4 * np.cos(y * np.pi / 3)
        weave += 3 * (((x // 3 + y // 3) % 2) * 2 - 1)
        weave += rng.normal(0, .6, (224, 224))
        rgb = np.array(palette, dtype=float)[None, None, :] + weave[:, :, None]
        seam_y = 112 + 2 * np.sin(x / 9)
        thread = np.abs(y - seam_y) <= 1.5
        rgb[thread] = np.array([210, 193, 157])
        stitch = (np.abs(y - seam_y) < 4) & ((x % 16) < 2)
        rgb[stitch] = np.array([173, 154, 123])
        Image.fromarray(np.rint(rgb).clip(0, 255).astype(np.uint8)).save(folder/f'synthetic_{i+1}.png')


def prepare_inputs(root):
    inputs = root/'inputs'
    inputs.mkdir()
    make_images(inputs)
    with (inputs/'images.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['id', 'path'])
        writer.writerows([(f'synthetic_{i}', f'synthetic_{i}.png') for i in [1, 2]])
    # The pipeline hashes checkpoint paths. These JSON descriptors document the
    # substitute rules; they are NOT torch checkpoints and contain no weights.
    for name in ARCHITECTURES:
        write_json(inputs/f'{name}_demo.json', dict(synthetic_demo=True,
                   compatibility_identifier=name, **MODEL_INFO[name], notice=NOTICE))
    config = dict(device='cpu', batch_size=2, save_examples=True, images_csv='images.csv',
                  classifiers=[dict(name=n, checkpoint=f'{n}_demo.json') for n in ARCHITECTURES],
                  generators=[dict(id=f'demo_{n}', guiding_classifier=n, target=TARGET,
                                   trial=1, report_repeat=1, condition='Reference',
                                   checkpoint=f'{n}_demo.json') for n in ARCHITECTURES])
    write_json(inputs/'demo_config.json', config)
    return load_config(inputs/'demo_config.json')


def check_results(results):
    """Verify actual pipeline outputs, never manufacture target hits or CSV values."""
    cases = list(read_jsonl(results/'cases.jsonl'))
    rows = list(read_jsonl(results/'predictions.jsonl'))
    if len(cases) != 6 or len(rows) != 18 or sum(r['self_evaluation'] for r in rows) != 6:
        raise RuntimeError('Unexpected demo counts.')
    for case in cases:
        if not 0 < case['changed_pixels'] < 224 * 224:
            raise RuntimeError('Expected a localized change in every demo case.')
        with np.load(results/case['tensor'], allow_pickle=False) as data:
            if data['normalized_rgb'].dtype != np.float32 or not np.isfinite(data['normalized_rgb']).all():
                raise RuntimeError('Invalid saved FP32 tensor.')
    for row in rows:
        numbers = [v for v in row.values() if isinstance(v, (int, float))]
        if not np.isfinite(numbers).all():
            raise RuntimeError('Nonfinite scalar output.')
        for field in ['original_probabilities', 'modified_probabilities']:
            p = np.array(row[field])
            if not np.isfinite(p).all() or not np.isclose(p.sum(), 1, atol=2e-6):
                raise RuntimeError('Invalid output probabilities.')
    responses = {n: max(float(np.max(np.abs(np.array(r['modified_probabilities']) -
                            np.array(r['original_probabilities'])))) for r in rows
                       if r['evaluation_classifier'] == n) for n in ARCHITECTURES}
    if not all(v > 1e-4 for v in responses.values()):
        raise RuntimeError('A demo classifier did not respond to input changes.')
    for name in ['paper_figure9_metrics.csv', 'paper_table4_ablation_overall.csv',
                 'paper_figure9_outcome_distribution.csv']:
        table = visualization.read_csv(results/'tables'/name)
        if not table or any(r['paper_protocol_complete'] != 'False' for r in table):
            raise RuntimeError('This partial demo must not count as the paper protocol.')
    return dict(generated_cases=len(cases), evaluations=len(rows), self_evaluations=6,
                off_diagonal_evaluations=12, finite_outputs=True,
                localized_changes=True, max_probability_change_by_evaluator=responses,
                paper_protocol_complete=False)


def comparison_preview(root):
    # Only arrange existing PNGs: generation, masks and metrics stay in the pipeline.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(6, 3, figsize=(8, 14))
    for row, (name, image_id) in enumerate((n, i) for n in ARCHITECTURES for i in [1, 2]):
        folder = root/'results/examples'/f'demo_{name}'/f'synthetic_{image_id}'
        for col, (filename, title) in enumerate([('original.png', 'Original'),
                  ('modified.png', 'Modified'), ('difference_mask.png', 'Binary mask')]):
            with Image.open(folder/filename) as im:
                axes[row, col].imshow(np.array(im), cmap='gray', vmin=0, vmax=255)
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(title)
        axes[row, 0].set_ylabel(f"{MODEL_INFO[name]['alias']} / image {image_id}")
    fig.suptitle('Synthetic Demo | Untrained substitute models', fontsize=16)
    fig.text(.5, .008, 'Procedural patterns only. Class labels do not establish real defects.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .02, 1, .975))
    fig.savefig(root/'synthetic_demo_comparison.png', dpi=150)
    plt.close(fig)


def run_demo(output):
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)  # Refuse even a pre-existing empty folder.
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    metadata = dict(status='running', synthetic_data=True, seed=SEED, device='cpu',
                    trained_paper_models_used=False, model_type='Deterministic rule-based nn.Module substitutes',
                    compatibility_identifiers=MODEL_INFO, target_id=TARGET,
                    target_name=CLASS_NAMES[TARGET], target_name_is_identifier_only=True,
                    notice=NOTICE, purpose='Exercise generation, cross-evaluation, metrics, tables and plots',
                    output_locations=dict(inputs='inputs/', results='results/',
                        cases='results/cases.jsonl', predictions='results/predictions.jsonl',
                        tables='results/tables/', figures='results/figures/',
                        examples='results/examples/', comparison='synthetic_demo_comparison.png'))
    write_json(root/'demo_metadata.json', metadata)
    (root/'DEMO_README.txt').write_text(NOTICE + '\n\n' +
        'Demo C / R / E use convnext_tiny / resnet50 / efficientnet_v2_s identifiers\n'
        'ONLY for pipeline compatibility, including labels in the unchanged CSVs/plots.\n'
        'They are NOT ConvNeXt, ResNet or EfficientNet architectures/weights.\n'
        'Reference and target 10 (Overlapped stitch) are compatibility labels only.\n'
        'There is no training or optimization of these demo models.\n'
        'Normal, Overlapped stitch and Stain & damage are synthetic logit labels only.\n'
        'inputs/: procedural PNGs, manifest, config and non-weight JSON descriptors.\n'
        'results/: unchanged pipeline FP32 tensors, examples, predictions, CSVs, plots.\n'
        'synthetic_demo_comparison.png: original / modified / mask contact sheet.\n'
        'Run this demo script, not the research CLI, with inputs/demo_config.json: its\n'
        'JSON descriptors are not research checkpoints. No reference_results are read.\n'
        'To repeat, choose a NEW output directory; existing directories are refused.\n', encoding='utf-8')
    config = prepare_inputs(root)
    # Temporary patches restore the original loaders even when a pipeline call fails.
    with patch.object(pipeline, 'load_generator', side_effect=lambda item, device:
                      DemoGenerator(item['guiding_classifier']).to(device).eval()), \
         patch.object(pipeline, 'load_classifier', side_effect=lambda item, classes, device:
                      DemoClassifier(item['name']).to(device).eval()):
        pipeline.generate(config, root/'results')
        pipeline.evaluate(config, root/'results')
    reporting.summarize(root/'results')
    visualization.visualize(root/'results')
    for folder in ['inputs', 'results', 'results/tables', 'results/figures']:
        (root/folder/'SYNTHETIC_DEMO.txt').write_text(NOTICE + '\n'
            'C/R/E and architecture names label demo substitutes only; see DEMO_README.txt in the demo root.\n',
            encoding='utf-8')
    checked = check_results(root/'results')
    comparison_preview(root)
    metadata.update(status='complete', validation=checked)
    write_json(root/'demo_metadata.json', metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument('--output', required=True, type=Path, help='NEW directory for demo inputs and results')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new directory. Nothing was overwritten.')
    run_demo(args.output)
    print(NOTICE)
    print('Completed: 6 generated cases; 18 evaluations (6 self / 12 off-diagonal).')
    print('Output:', args.output.resolve())
    print('Start with DEMO_README.txt and synthetic_demo_comparison.png.')


if __name__ == '__main__':
    main()
