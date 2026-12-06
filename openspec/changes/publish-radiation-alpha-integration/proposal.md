# Proposal

## Why

The 7 December external integration needs published, reproducible continuous radiation functionality. The alpha value implementation and scientific evidence are complete, core 0.2.3 is published, and the user explicitly authorises completing bridge and alpha releases without weakening gates.

## What Changes

- Integrate the additive existing-stack constitutive sampler and release mode/Python 0.3.1 using established version contracts.
- Promote the bounded Green candidate to a standalone public package/repository, Rust 0.1.0-alpha.1 and Python 0.1.0a1, with registry-only core 0.2.3 dependencies and tested release workflows.
- Independently review API/evidence, exercise packaged Rust and clean Python wheels, preserve provenance, and verify actual public-index installation.
- Add an executable released-API slab-mode to polarisation-current to radiation smoke test and a standalone external handoff.
- Record initial registry/trusted-publisher setup requirements explicitly; never bypass an unavailable publisher or silently use local artifacts as released functionality.

## Capabilities

### New Capabilities

- `radiation-alpha-release`: published and qualified bounded radiation operators and existing-stack bridge.

### Modified Capabilities

None.

## Impact

Existing mode bindings, new Green repository/package and programme records. Work remains isolated; accepted artifacts and original dirty checkouts preserved. No planar simulation abstraction, source-grid ownership, physical derivative claim or full reduced solver. T05 is a subsequent dependency-gated package.
