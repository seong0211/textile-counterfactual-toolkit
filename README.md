# Textile Counterfactual Research Toolkit

Tools for analyzing visual decision cues in textile defect classifiers through
localized counterfactual image generation and cross-classifier evaluation. The
toolkit includes generator training, evaluation, metric calculation, ablation
configuration and result visualization.

Related manuscript: *Counterfactual analysis of visual decision cues in deep
learning-based textile defect classifiers* (submitted; not yet published).

Private research repository. Public release and licensing remain pending.

## Example Results

![Recorded Overlapped stitch example: original image, ConvNeXt-guided modification, binary difference mask and predictions from three classifiers.](docs/assets/paper_example.png)

This recorded study example (Clean2, image bn163) targets **Overlapped stitch** using
ConvNeXt-Tiny as the guiding classifier. ConvNeXt-Tiny and EfficientNetV2-S predict
Overlapped stitch, while ResNet50 predicts Stain & damage for the same modified image.
The comparison illustrates differing classifier responses to the generated visual cues;
it does not establish identical internal representations or aggregate performance.

These are saved research outputs, **not results of the synthetic demo**. Probabilities
come from stored continuous FP32 evaluation; the PNGs are display previews.
The binary mask uses a maximum 8-bit RGB difference greater than 15, distinct from
the quantitative changed-pixel metric. [Stored predictions](docs/assets/paper_example_predictions.csv)
provide the values before display rounding. Research images and trained weights are
not required for the separate synthetic Quick Start below.

## Installation

Tested on Windows CPU with Python 3.10.20, PyTorch 2.5.1+cpu and torchvision 0.20.1+cpu.
Use a separate Python environment and install a matching PyTorch/torchvision pair first.
Run these commands from the project directory after activating that environment:

```sh
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m textile_cf --help
```

Ordinary installation with `python -m pip install .` was also checked.
See [tested dependency versions](requirements-tested.txt). Installation may require
internet access; the installed demo does not.

## Quick Start

```sh
python scripts/run_demo.py --output runs/demo_01
```

The CPU demo needs no research data, trained checkpoints or additional dependencies.
It generates two procedural images, six modified cases and eighteen evaluations
(six self-evaluations and twelve cross-evaluations). Model names and defect labels
are compatibility identifiers, not trained research models or ground truth.

Start with `runs/demo_01/DEMO_README.txt` and `demo_metadata.json`.
Images, tables and plots are in `results/examples/`, `results/tables/` and
`results/figures/` under that directory. Existing output directories are refused;
use a new path for each run. Demo rule descriptors are not checkpoints: run them
through `run_demo.py`, not the research CLI.

## Data and Checkpoints

Research runs require separately supplied images and trained weights. Copy
`configs/example.json` to `configs/example.local.json` and
`configs/images.example.csv` to `configs/images.local.csv`, then set the manifest,
checkpoint paths and checkpoint class order. JSON paths are relative to the JSON
file; image paths are relative to the CSV. Example paths do not contain actual data.

The historical mapping in `configs/paper_reference.json` is retained locally because
a repeat-mapping test reads it. Its external transfer remains pending approval.
It cannot run without matching checkpoints and a complete image manifest.
See [experiment preparation](docs/experiments.md).

## Training and Evaluation

Train one target with a selected guiding classifier and condition:

```sh
python -m textile_cf train --config configs/example.local.json --output runs/train_C_ref_10 --classifier convnext_tiny --target 10 --condition Reference --seed 42
```

Provide separate generator-training and validation image folders. Training does not
start unless `train` is invoked. Generation, evaluation and analysis run as follows:

```sh
python -m textile_cf generate --config configs/example.local.json --output runs/example_01
python -m textile_cf evaluate --config configs/example.local.json --output runs/example_01
python -m textile_cf summarize --output runs/example_01
python -m textile_cf visualize --output runs/example_01
```

Alternatively, `python -m textile_cf run --config configs/example.local.json --output runs/example_01`
executes all four stages. Choose either approach for a new output directory;
completed result files are not overwritten. All classifiers evaluate the same
continuous FP32 modified tensor, not a reloaded PNG preview.

## Ablation Study

Reference uses U-Net with lambda 10. A1 disables stochastic perturbation;
A2/A3 use lambda 1/100; A4 uses SegNet with lambda 10.
For example, train A4 with a new output path:

```sh
python -m textile_cf train --config configs/example.local.json --output runs/train_C_A4_10 --classifier convnext_tiny --target 10 --condition A4 --seed 42
python scripts/plan_experiments.py --output runs/experiment_jobs.csv --base-seed 42
```

The planner writes a job list; it does not launch training. A4 is an architecture
comparison, not an isolated skip-connection removal. See [experiment definitions](docs/experiments.md).

## Outputs and Metrics

| Output | Contents |
| --- | --- |
| `cases.jsonl`, `predictions.jsonl` | Generated cases, classifier probabilities, predictions and repeat metadata |
| `examples/` | Original/modified previews and binary difference masks |
| `tables/` | Cross-evaluation matrices, failure distributions and metric/ablation summaries |
| `figures/` | Matrix and distribution plots in PNG, SVG and PDF |

Target hits use the predicted argmax class. Reward, Loss, MSE and changed pixels
are calculated from continuous tensors/probabilities. The quantitative changed-pixel
threshold and binary display-mask threshold differ. Full formulas, CSV definitions,
denominators and repeat handling are in [Outputs and Metrics](docs/experiments.md#outputs-and-metrics).

## Validation and Limitations

Previous validation passed 30 functionality tests, editable and ordinary package
installation, dependency checks and CLI checks. The synthetic demo ran offline on
CPU. These are recorded checks, not a new run for this documentation revision.
See [validation summary](VALIDATION.txt).

The full manuscript experiments have not been rerun using this package. Other OS/GPU
combinations and universal dataset/model support are not established. Natural-language
explanations, VLM/LLM/RAG modules and a GUI are not implemented.
See [source and preservation notes](docs/source_notes.md).

## Citation

Software: Textile Counterfactual Research Toolkit, version 0.1.0.
Related manuscript: *Counterfactual analysis of visual decision cues in deep
learning-based textile defect classifiers* (submitted).

Software authorship is not yet confirmed; no formal `CITATION.cff`, DOI or
publication date is supplied. Manuscript authorship is not assumed to determine
software authorship.

## License

No open-source license has been selected or granted. See [LICENSE_PENDING.txt](LICENSE_PENDING.txt).
Use and external hosting remain subject to the relevant rights and disclosure decisions.
