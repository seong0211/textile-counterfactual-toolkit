# Source and preservation notes

The generator and training implementations originate from the existing textile
counterfactual study. The U-Net and SegNet architectures, RGB action mapping,
training routines, metric definitions and experiment conditions are retained.
Portable configuration, complete-case evaluation, repeat-grid validation,
and paper-specific summaries organize those routines for reuse.
The original machine-specific main block and notebook display import were omitted
during packaging; this is not an assertion of numerical equivalence for a full study run.

The original source paths, source hashes, adaptation history and detailed validation
logs are preserved in the local internal archive. That provenance manifest is omitted
from this repository; its disclosure scope remains subject to approval. This summary does
not replace any required contributor, copyright or third-party notice. Existing source
headers are unchanged. Software code and usage documentation are covered by the
[MIT License](../LICENSE), copyright (c) 2026 Jeju National University
Industry-Academic Cooperation Foundation. Third-party notices and rights remain unchanged.

The preserved training log describes a plateau rollback, but the implementation does
not perform that rollback. No such behavior was added. The original training-preview
heatmap is retained; exported analysis examples use the documented binary mask.

The README illustration is an unchanged copy of the recorded Clean2 research overview,
with its saved three-classifier prediction CSV. It is a stored study result, not a new
experiment. The original study assets and complete internal provenance remain in the
local archive. The example was originally added during private review. The repository
is now public. The recorded research image and prediction CSV are excluded from the
software MIT License; no additional rights to these materials are granted by that
license. Existing patent-related rights are not modified by this documentation update.
The full dataset is not supplied.
Research execution requires separately supplied images and trained checkpoints.
