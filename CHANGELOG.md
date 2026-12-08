# Changelog

## 0.1.0 (Unreleased)

### Added

- Generator training, localized RGB-action generation and same-tensor cross-classifier evaluation.
- Reference and A1–A4 configurations with U-Net and SegNet support.
- Per-case metrics, class/condition summaries and paper-specific aggregation.
- Explicit source/report repeat labels and incomplete-grid validation.
- Image/mask export, cross-evaluation matrices and distribution plots.
- Offline synthetic demo and 30 functionality tests.
- Installation, usage and experiment documentation.

### Documentation

- Separated concise usage instructions from detailed experiment definitions.
- Replaced the README synthetic illustration with the saved Clean2 research example
  and its prediction CSV for private review; retained the executable synthetic demo.
- Kept full research data, aggregate reference results and detailed internal provenance separate.
- Preserved existing source, tests, configuration and dependency files.

### Limitations

- Full research data and trained checkpoints are not supplied.
- Complete manuscript experiments have not been rerun with this package.
- License, software authorship and public release remain unresolved.
