# Bounded correction qualification — 8 December 2026

The maintainer authorised implementation, PR integration, merge and publication
without another approval stop after accepting the explicit finite-distance
recovery direction. No strict tolerance or accepted spectral point is changed.

## Scientific evidence

- All six public SOI TE/TM cases return finite-distance fields with the complete
  220 nm silicon / 1.49 micrometre BOX / silicon-substrate stack.
- Independent scalar Maxwell fields are converged with mpmath1.3.0 at
  50/80/120 decimal digits. The checked-in Rust and Python fixtures retain
  all six electric and impedance-scaled magnetic components. Regeneration of
  the Python JSON from the public independent script is byte-for-byte identical.
- Common-gauge six-component relative errors on the local candidate are
  6.57e-16,5.90e-16,3.79e-16 (TE) and3.21e-16,5.66e-16,1.05e-15 (TM).
  These are finite-sample measurements, not rigorous domain-wide bounds.
- All directed physical-interface tangential checks and local exterior outgoing
  relations pass. Complex-amplitude covariance, conditioned TM Transfer2 versus
  Scatter2 and an identical-material BOX split also pass. Matching choice and
  raw gauge are independent of the caller's sample list.
- Wrong incoming substrate sheet and an effective-index displacement1e-6 are
  rejected independently. Invalid matching settings and an exact-zero matching
  limit retain explicit failures. Finite-distance recovery is explicitly refused
  as a qualification for scalar pole normalisation.
- Strict recovery still fails the same five cases at unchanged limits; the
  previously successful longest-wavelength TM case remains successful.

## Engineering qualification

Local all-target/all-feature Rust suite passed, as did the no-default-features
suite and doctests (one existing documentation test remains ignored). The four
focused internal controls and two independent-field integration tests pass.
The installed candidate wheel passes all426 Python tests, including seven
new SOI/record tests. Compiler minimum and final-head registry/archive/clean-wheel
CI remain normal publication gates; this local evidence does not replace them.

Rust1.96 `clippy -D warnings` encounters two pre-existing `nonminimal_bool`
warnings in unchanged tabulated.rs392/488. They are outside this correction;
no unrelated refactor or lint relaxation was introduced.

## Performance

Same local candidate, public Python profile call including native evaluation,
serialisation and array conversion, median of seven warm calls:

| Samples | Strict, successful TM case | Finite-distance | Returned E/H bytes |
|---|---:|---:|---:|
|64|0.230 ms|0.352 ms|6144|
|1024|2.70 ms|4.54 ms|98304|
|8192|23.1 ms|32.7 ms|786432|

No production speedup is claimed. Finite-distance recovery uses three existing
core evaluations (the original diagnostics, original probes and reflected ray),
plus linear sample assembly. Output storage scales linearly with sample count;
these output-byte measurements are not a native peak-memory measurement.
Strict default evaluation adds no reflected-stack work.

## Limitations

The opt-in path requires positive-index lossless isotropic open stacks, at least
two finite layers, positive real frequency and locally outgoing exterior sheets
away from thresholds. Zero/nonfinite rays and unsupported cases fail explicitly.
The original one-sided diagnostics are retained even when outside strict gates.
Leakage accuracy remains unestablished; matching does not certify tiny Im(beta),
lifetime, divergent-tail power, physical completeness or pole normalisation.
No new tensor, PML, material-derivative or modal-sensitivity support is claimed.

Core prerequisite PR46 adds only owned field-container construction and prepares
0.2.6. Mode/Python0.4.0 documents the new Rust settings fields and optional Python
keyword. Registry artifacts and exact final commit identifiers must be appended
when publication qualification completes.
