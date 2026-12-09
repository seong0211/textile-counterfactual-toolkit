# Experiment guide

This guide records the implemented protocol and numerical definitions. It does not
report a new reproduction or authorize external transfer of the method/configuration.

## Workflow

```mermaid
flowchart LR
    A[Input images and pretrained models] --> B[Counterfactual generation]
    B --> C[Cross-classifier evaluation]
    C --> D[Metric calculation]
    D --> E[Result aggregation and visualization]
```

Research runs supply image manifests, pretrained checkpoints and experiment
configuration. Outputs include modified-image previews, continuous FP32 tensors,
prediction records, CSV tables and plots. Input images and trained checkpoints
must be supplied separately for generation and evaluation.

## Data and execution

For StitchingNet sources and download links, see the [dataset overview](../README.md#dataset).
After extracting the dataset, select the input images for your experiment and prepare
trained classifier and generator checkpoints separately.

Copy `configs/example.json` to `configs/example.local.json` and
`configs/images.example.csv` to `configs/images.local.csv`. Set `images_csv`, image paths
and checkpoint paths. Use `id,path` CSV columns with unique image IDs and set
`images_csv` to `images.local.csv` in the copied JSON. JSON paths resolve relative to the JSON
file; image paths resolve relative to the CSV file. Supply ordered checkpoint class names exactly as stored in the
weights. English display names are defined in `textile_cf/io.py`.

```sh
python -m textile_cf run --config configs/example.local.json --output runs/example_01
```

Or run stages separately:

```sh
python -m textile_cf generate --config configs/example.local.json --output runs/example_01
python -m textile_cf evaluate --config configs/example.local.json --output runs/example_01
python -m textile_cf summarize --output runs/example_01
python -m textile_cf visualize --output runs/example_01
```

Generation requires a new output directory. Later stages refuse to replace existing result
files/directories. For reruns use a new output directory. Large runs save one compressed
continuous tensor per case; provision sufficient disk space. `save_examples: false` disables
PNG examples without affecting the tensor-based evaluation.

### Paper reference configuration

`configs/paper_reference.json` maps the 150 historical Reference generators and three
classifiers to **portable placeholder paths**, with their recorded SHA-256 hashes.
It is not runnable until the matching weights and a complete image manifest are supplied.
The example CSV contains only two placeholder rows, not the paper's 143 images.

The paper design is 143 images x 10 targets x 5 runs = 7,150 generated cases per guide.
Three guides give 21,450 generated cases and 64,350 evaluations including the diagonal;
the six off-diagonal directions give 42,900 evaluations. No generation-success filter is
applied. ResNet historical source trials 2–6 are retained as source IDs; `report_repeat`
maps them to reporting repeats 1–5. Original historical Full seeds are not all available.

Historical aggregate results and the detailed source manifest are not included in this
repository. Portable wrappers
have not rerun the complete paper experiment; CPU/GPU and batch/backend differences may
change borderline outputs. The paper generated with cuDNN TF32 allowed and evaluated with
TF32 disabled; these stages remain separate and recorded in run metadata.

## Generator training and ablation

Provide separate normal-image training and validation folders for each guiding classifier.
Training validation is the historical 11-image selection set, **not** the held-out 143-image
evaluation set. The legacy function named `run_test_once` performs this training validation.

```sh
python -m textile_cf train --config configs/example.local.json --output runs/train_C_A1_10 --classifier convnext_tiny --target 10 --condition A1 --seed 42
```

Conditions: Reference (U-Net, lambda 10), A1 (stochastic perturbation disabled),
A2 (lambda 1), A3 (lambda 100), A4 (SegNet, lambda 10). Reference/A2/A3/A4 start
with epsilon 0 and switch to 0.2 on a validation plateau; validation/inference epsilon is 0.
A4 compares architectures and is not an isolated removal of a single skip connection.
The preserved training routine saves loss plots, checkpoints and Excel logs.

One command trains one target/condition/repeat. `scripts/plan_experiments.py` creates a CSV
of all paper-style jobs, without launching training. Training seeds in the plan are newly
specified, not recovered historical seeds. Run `--max-epochs 1` only as a local smoke check.

## Outputs and Metrics

### Metric definitions

- Target hit: `argmax(modified probabilities) == target`; no 0.5 cutoff.
- Displayed class probabilities: uncapped softmax outputs.
- Reward: `min(P_modified_target, 0.99) - P_original_target`.
- MSE: mean squared difference in **ImageNet-normalized tensor space**.
- Native loss: `1 - reward / (1 + lambda * MSE)`.
- Reference loss: same expression with lambda 10 for comparisons across conditions.
- Changed pixels: any normalized RGB channel absolute difference **> 0.01**.
- Binary display mask: maximum **rounded 8-bit RGB** channel difference **> 15**.
- Generator action threshold: 5 in RGB255 units; this is separate from both metrics above.

`failure_summary.csv` includes only off-diagonal target misses. Normal and other-defect
percentages use target misses as denominator. The defect breakdown additionally reports
percentages among other-defect predictions. A zero denominator is left empty, not reported
as a measured 0%. Ablation mean/min/max/sample SD are computed across generator-level means;
single-run SD is empty. Example images are illustrative, not proof of physical defect identity.

### Paper-specific summaries

The `summarize` command writes the three CSVs below to `tables/`,
using only the supplied `predictions.jsonl`. It does not substitute the reference CSVs
or published numbers. Existing `generator_metrics.csv` and `ablation_by_class.csv`
keep their original numerical definitions: average cases within each generator, then
calculate statistics across those generator means. Those extrema are **not** Figure 9A/B.

| File | Scope and calculation |
| --- | --- |
| `paper_figure9_metrics.csv` | Reference self-evaluation, per guiding classifier and target. For each image, compute reward/loss max, average and min across repeats, then average those statistics across images. Loss uses `native_loss`. MSE and changed pixels/percent are averaged across repeats per image, then across images. |
| `paper_table4_ablation_overall.csv` | Self-evaluation for each guiding classifier and condition (Reference/A1–A4). Pool all available individual cases across targets, including target misses. Means are case-weighted, not equally weighted averages of class means. |
| `paper_figure9_outcome_distribution.csv` | Reference self-evaluation by guide plus `Overall`. Count cap achievements, sub-cap target hits and target misses. Off-diagonal predictions and ablation cases are excluded. |

Field definitions:

- Figure 9A–D: `n_images`, `n_runs`, `n_cases` describe the observed image-by-repeat
  grid. `reward_max/avg/min` and `loss_max/avg/min` are the averages of image-specific
  statistics. `mse_mean`, `changed_pixels_mean`, `changed_percent_mean` use the same
  two-stage averaging. `trial_ids`, `report_repeat_ids` and `repeat_mapping` record
  the source-to-report labels; list/mapping fields are JSON strings within CSV cells.
- Table 4: `n_targets`, `n_cases` describe observed coverage. `mean_reward`, `mean_mse`,
  `mean_changed_pixels`, `mean_changed_percent` average individual cases.
  `target_class_hits` counts hits and `target_class_hit_rate_percent` is 100 times
  hits divided by all cases. `n_images_min/max`, `n_runs_min/max` and
  `repeat_mapping_by_target` expose partial or uneven coverage.
- Figure 9E: `cap_count/percent` uses `cap_achievement`; `subcap_hit_count/percent`
  counts `target_hit == 1` and `cap_achievement == 0`; `target_miss_count/percent`
  counts `target_hit == 0`. Percentages use `n_cases` as the denominator.
  `target_hit_rate_percent` combines the first two categories. Their counts must sum
  to `n_cases`; a cap achievement that is not also a hit is rejected. No 0.5 rule is used.

`paper_protocol_complete` is a **row-scoped design check**:

- Figure 9A–D: the row has the same 143 images in each of five repeats.
- Table 4: the row contains targets 1–10 with the same 143 images throughout and five
  repeats per target for Reference (7,150 cases) or one for an ablation (1,430 cases).
- Figure 9E: each guide satisfies its Reference Table 4 scope. `Overall` additionally
  requires all three guides and the same input image IDs across them.

A complete single class/guide row does not establish that all 30 Figure 9 groups or all
15 Table 4 groups are present. These flags do not verify historical image or weight identity.
Consistent smaller experiments are supported and flagged as partial. Only observed groups
are emitted; missing groups are not invented as zero results. With no Reference cases,
the Figure 9 files contain headers only. No inference or training is needed to summarize.

Repeat labels and validation:

- `trial` remains the actual source-run number. An explicit `report_repeat` is passed
  from config to `cases.jsonl`, `predictions.jsonl`, `generator_metrics.csv` and
  `case_predictions.csv`. `report_repeat_source` records `explicit` or `trial_fallback`.
- If absent, the report label equals the recorded trial. Old result files are handled
  this way without rewriting them. A ResNet trial 2 is **not** automatically relabeled 1;
  the historical 2–6 → 1–5 mapping applies only when explicitly supplied.
- Duplicate trial/report labels within a condition/guide/target, duplicate image/run
  records, inconsistent case metadata and unequal image sets across repeats are errors.
  Validation occurs before creating the `tables` directory.
- Generation/evaluation metadata records `experiment_generators` and
  `expected_image_ids`, so missing entire declared runs/images can also be detected.
  Legacy files lacking that plan are checked against the observed grid. An entirely
  absent, undeclared run cannot be inferred from those files alone. No trial number is
  synthesized to fill a gap. `definitions.json` states the available validation scope.

CLI commands and existing CSV names remain unchanged. Two repeat metadata columns are
appended to `generator_metrics.csv` and included in `case_predictions.csv`; consumers
that require an exact column count should allow these additions. Existing plot inputs
and plotting code are unchanged. The paper-specific outputs are data summaries, not additional Figure 9 plots.

### File map

```text
textile_cf/preserved_training.py   original generator and training functions
textile_cf/ablation_components.py SegNet and controlled condition patches
textile_cf/training.py            portable training entry point
textile_cf/models.py              strict checkpoint loading
textile_cf/pipeline.py            generation and cross-classifier evaluation
textile_cf/metrics.py             numerical definitions
textile_cf/reporting.py           counts and CSV tables
textile_cf/paper_reporting.py     paper-specific statistics and repeat-grid validation
textile_cf/visualization.py       plots and matrices
configs/                         examples and paper protocol
tests/                           synthetic correctness tests
```
