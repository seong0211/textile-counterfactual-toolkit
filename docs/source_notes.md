# Source and preservation notes

The generator and training implementations originate from the existing textile
counterfactual study. The U-Net and SegNet architectures, RGB action mapping,
training routines, metric definitions and experiment conditions are retained.
Portable configuration, complete-case evaluation, repeat-grid validation,
paper-specific summaries and a synthetic demo organize those routines for reuse.
The original machine-specific main block and notebook display import were omitted
during packaging; this is not an assertion of numerical equivalence for a full study run.

The original source paths, source hashes, adaptation history and detailed validation
logs are preserved in the local internal archive. That provenance manifest is omitted
from this candidate until its external-transfer scope is approved. This summary does
not replace any required contributor, copyright or third-party notice. Existing source
headers and the license-pending notice are unchanged; rights and software authorship
remain unresolved.

The preserved training log describes a plateau rollback, but the implementation does
not perform that rollback. No such behavior was added. The original training-preview
heatmap is retained; exported analysis examples use the documented binary mask.

The README illustration is an unchanged copy of the recorded Clean2 research overview,
with its saved three-classifier prediction CSV. It is not a new experiment or an output
of the synthetic demo. The original study assets and complete internal provenance remain
in the local archive. This selected example was added at the user's request for private
hosting; this does not authorize public release, assign a license or supply the full dataset.
The separate synthetic demo and its procedural inputs remain unchanged.
