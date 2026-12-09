# Textile Counterfactual Research Toolkit

Tools for analyzing visual decision cues in textile defect classifiers through
localized counterfactual image generation and cross-classifier evaluation. The
toolkit includes generator training, evaluation, metric calculation, ablation
configuration and result visualization.

Related manuscript: *Counterfactual analysis of visual decision cues in deep
learning-based textile defect classifiers* (submitted; not yet published).

## Example Results

![Recorded Overlapped stitch example: original image, ConvNeXt-guided modification, binary difference mask and predictions from three classifiers.](docs/assets/paper_example.png)

This recorded study example (Clean2, image bn163) targets **Overlapped stitch** using
ConvNeXt-Tiny as the guiding classifier. ConvNeXt-Tiny and EfficientNetV2-S predict
Overlapped stitch, while ResNet50 predicts Stain & damage for the same modified image.
The comparison illustrates differing classifier responses to the generated visual cues;
it does not establish identical internal representations or aggregate performance.

These are saved research outputs. Probabilities come from stored continuous FP32
evaluation; the PNGs are display previews.
The binary mask uses a maximum 8-bit RGB difference greater than 15, distinct from
the quantitative changed-pixel metric. [Stored predictions](docs/assets/paper_example_predictions.csv)
provide the values before display rounding. Running the research pipeline requires
separately supplied input images and trained checkpoints.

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
internet access.

## Data and Checkpoints

### Dataset

This study uses a textile image dataset based on StitchingNet (Jung et al., 2025),
covering 11 fabric types, one normal class, and ten defect classes.

The original StitchingNet dataset is available through the
[official GitHub repository](https://github.com/hyungjungkim/StitchingNet), with downloads on
[Kaggle](https://www.kaggle.com/datasets/hyungjung/stitchingnet-dataset) and
[Mendeley Data](https://data.mendeley.com/datasets/6tdthsjgfc/1).
StitchingNet is licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); this dataset license
is separate from the toolkit's MIT software license.

### Preparation

Download and extract StitchingNet, then prepare the input image manifest and model
checkpoints as described below. Downloading the original dataset alone does not
reproduce the study's complete experiments.

Research runs require separately supplied images and trained weights. Copy
`configs/example.json` to `configs/example.local.json` and
`configs/images.example.csv` to `configs/images.local.csv`, then set the manifest,
checkpoint paths and checkpoint class order. The CSV uses `id,path` columns with
unique image IDs; set `images_csv` to `images.local.csv` in the copied JSON.
JSON paths are relative to the JSON file; image paths are relative to the CSV.
Example paths do not contain actual data. Once images and trained classifier and
generator checkpoints are available, follow [Training and Evaluation](#training-and-evaluation).

The historical mapping in `configs/paper_reference.json` is retained because
a repeat-mapping test reads it.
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

The current suite passed all 28 functionality tests. Previous validation covered
editable and ordinary package installation, dependency checks and CLI checks.
See [validation summary](VALIDATION.txt).

The full manuscript experiments have not been rerun using this package. Other OS/GPU
combinations and universal dataset/model support are not established. Natural-language
explanations, VLM/LLM/RAG modules and a GUI are not implemented.
See [source and preservation notes](docs/source_notes.md).

## Citation

Software: Textile Counterfactual Research Toolkit, version 0.1.0.
Related manuscript: *Counterfactual analysis of visual decision cues in deep
learning-based textile defect classifiers* (submitted).

No formal `CITATION.cff`, software DOI or publication date is supplied.
The software copyright holder is identified in [LICENSE](LICENSE); this does not
define manuscript authorship or individual software contributions.

Original StitchingNet paper:

Jung, W.-K., Kang, J., Kwon, W., and Kim, H. (2025). StitchingNet and deep transfer
learning method for sewing stitch defect detection. *Journal of Computational
Design and Engineering*, 12(4), 140–154. https://doi.org/10.1093/jcde/qwaf037

## License

The software code and accompanying usage documentation in this repository are
licensed under the [MIT License](LICENSE).

The StitchingNet dataset is licensed separately under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Actual research images and evaluation results, including
`docs/assets/paper_example.png` and `docs/assets/paper_example_predictions.csv`,
are excluded from the MIT License. Third-party materials remain subject to their
respective rights and licenses.
