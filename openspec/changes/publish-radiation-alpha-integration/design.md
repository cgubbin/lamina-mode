# Design

## Context

Existing alpha: 56 Rust tests, 431 Python tests, independent Fresnel/Gaussian and scaling evidence. Core 0.2.3 registry artifact verified. Existing mode main b9e97c0; established mode/Python release checker requires equal package versions. Green currently has no upstream repository or registered publisher accessible through these tools.

## Goals / Non-Goals

Release exactly the bounded value operators and additive sampler, then validate a public slab-mode/current workflow. No schedule-driven relaxation, T05 expansion before publication, or simulation-grid abstractions.

## Decisions

Mode/Python 0.3.1 preserves its existing within-repository version contract; update its core minimum and pinned release commit to 0.2.3. Green uses independent prerelease versioning. Green Rust depends only on published core/units/numerical packages; Python reuses released lamina-py>=0.3.1,<0.4 stack interpretation. Prefer existing tag-triggered trusted publishing; new project initial registration is an explicit external prerequisite, not an excuse to bypass provenance. Keep numerical sources unchanged except demonstrated packaging/API defects. Support Linux x86_64 and test actual Python 3.10/3.13 wheels in CI before claiming them. Preserve bulk-array ownership and typed/indexed failures.

## Acceptance

Retain 56 Rust value tests, full existing binding suite plus sampler/radiation tests, strict targeted checks, Gaussian reference/convergence and factorisation scaling evidence. Extracted Rust crate must resolve only registry dependencies. Clean wheel environments must use published dependencies; final smoke runs from public index artifacts without source paths. Verify registry checksums/provenance and installation. Review real APIs, finite/empty/overflow/source failure handling and supported backend/exterior restrictions. Retain explicit limitations and independent source-reconstruction error distinction.

## Risks / Trade-offs

Initial crate/PyPI publisher ownership cannot be inferred from GitHub write access. Prepare concrete artifacts/workflow identity before requesting necessary user registration. Avoid speculative general release infrastructure. Existing mode unrelated lint warnings remain documented; do not refactor them.

## Migration Plan

Mode bridge PR/CI/integration and registry releases first; Green registry-only rebuild and standalone CI next, then approved alpha publication and public-index smoke. Preserve exact source/artifact tuples and resumable handoff. T05 follows publication under a separate OpenSpec change.
