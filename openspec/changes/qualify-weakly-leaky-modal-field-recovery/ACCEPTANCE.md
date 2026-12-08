# Authorised correction — 8 December 2026

The maintainer accepted the explicit finite-distance recovery direction and
then authorised implementation, PR integration, merge and publication without
another approval stop. The strict default remains unchanged. The earlier
3 December decision below is historical; the current correction is specified
in design.md and qualified in validation.md.

# Reviewed direction — 3 December 2026

The user reviewed local relative outgoing error versus sampled global-field and
leakage accuracy, accepted retaining the strict field-recovery gate for now, and
approved the minimal values-only direction first. Existing basis pairing and
projection must remain protected by qualified fields. Small absolute quantities
are interpreted according to the application; their relative errors are not
silently ignored for loss, lifetime or Q-factor objectives.

First check the existing field-independent Rust workflow, then document or expose
it for Python where the combined modal_basis route is insufficient. The checked
Python0.3.0 surface lacks that standalone complex point workflow. Its bounded
additive proposal is expose-python-modal-points, with no partial-basis or new
precision policy authorised. Approval of that direction is not approval of an
unreviewed public signature or production implementation.
