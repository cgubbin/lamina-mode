# Spec Delta

## ADDED Requirements

### Requirement: Reproducible alpha publication
The release SHALL reuse existing stack material APIs, resolve Rust dependencies from published registries without source patches, and pass retained scientific and clean-wheel gates before publication. Actual package and artifact identities SHALL be recorded.

#### Scenario: Existing scalar or tensor stack
- **WHEN** a released stack is passed to the radiation operator
- **THEN** its supported constitutive models/rotations are sampled by the existing public sampler without a competing schema or scalarisation.

### Requirement: Released consumer workflow
A standalone example SHALL compute a continuous slab mode, obtain vectorial electric fields, form equivalent currents from generic vertical contrast, evaluate factorised radiation at caller-supplied coordinates and calculate both exterior powers from supplied Fourier amplitudes. It SHALL state all units and approximation limits.

#### Scenario: Clean external integration
- **WHEN** an external user installs the exact released versions in a clean environment
- **THEN** the executable example uses public APIs only, with no repository paths, company schema, planar grid abstraction or hidden local dependencies.

### Requirement: Explicit external release blockers
Unavailable initial publisher registration or failed gates SHALL be reported accurately. Local wheels SHALL NOT be described as publicly released artifacts.

#### Scenario: New package ownership unavailable
- **WHEN** registry registration is required but cannot be performed through available tools
- **THEN** concrete workflow/project configuration and reviewable verified artifacts are supplied, unaffected authorised work continues, and publication remains explicitly incomplete.
