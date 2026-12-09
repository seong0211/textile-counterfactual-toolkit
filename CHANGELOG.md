# Changelog

## 0.1.0 (Unreleased)

### Added

- Generator training, localized RGB-action generation and same-tensor cross-classifier evaluation.
- Reference and A1–A4 configurations with U-Net and SegNet support.
- Per-case metrics, class/condition summaries and paper-specific aggregation.
- Explicit source/report repeat labels and incomplete-grid validation.
- Image/mask export, cross-evaluation matrices and distribution plots.
- 28 functionality tests for the research toolkit.
- Installation, usage and experiment documentation.

### Documentation

- Applied the MIT License to software code and usage documentation; research images
  and evaluation results are excluded, and StitchingNet retains CC BY-NC 4.0.

- Separated concise usage instructions from detailed experiment definitions.
- Included the saved Clean2 research example and its prediction CSV.
- Updated repository-status and license notices after the repository became public.
- Kept full research data, aggregate reference results and detailed internal provenance separate.
- Preserved existing source, tests, configuration and dependency files.

### Removed

- Optional synthetic execution demo and its two dedicated tests.
- Demo commands and procedural-output instructions from the usage documentation.

### Limitations

- Full research data and trained checkpoints are not supplied.
- Complete manuscript experiments have not been rerun with this package.
- Research images and evaluation results are not covered by the software MIT License.
