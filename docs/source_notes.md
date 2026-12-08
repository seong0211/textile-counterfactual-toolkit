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

The documentation image is an unchanged copy of an existing synthetic-demo output,
not a real fabric sample or a newly executed experiment. Private hosting approval is
also required for code, method descriptions and demo materials before transfer.
