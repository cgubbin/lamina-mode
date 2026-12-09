# Proposal

## Why

A foreign numerical library can leave thread-local floating-point controls in flush-to-zero/denormals-are-zero mode, changing subsequent Lamina results near underflow. Lamina must establish a documented IEEE numerical environment at its computation boundaries and restore the saved caller environment without requiring the foreign library as a dependency.

## What Changes

- Inventory public numerical Rust and Python/native entrypoints across core, mode, Green and their concrete shared numerical dependencies; identify worker execution boundaries and callbacks.
- Establish architecture-specific, scoped numerical environment isolation, with x86-64 MXCSR coverage and explicit platform qualification.
- Require exact restoration on normal return, errors and supported panic unwinding, with nested and worker-task tests.
- Add native-harness FTZ/DAZ tests with underflow-sensitive physical and primitive references, without a Meep dependency.
- Measure incremental boundary overhead and end-to-end runtime; prepare a lamina-py patch release after numerical/compiler/wheel qualification.

## Capabilities

### New Capabilities

- `floating-point-environment-isolation`: numerical environment independence, scoped restoration and worker coverage at public computational boundaries.

### Modified Capabilities

None. Physical conventions, equations and tolerance contracts remain unchanged.

## Impact

Core0.2.6, mode/lamina-py0.4.0 and Green alpha8 sources are the inspected baselines. Original development checkouts remain preserved. Existing core/mode/Green sources contain no Rayon computation paths in the inspected revisions; include pre-existing Rayon pools in qualification without introducing production parallelism. Shared guard placement must follow actual dependency consumers rather than invent a general numerical framework. Implementation is blocked on a compiler-valid foreign-boundary strategy: Rust documents nondefault DAZ/rounding/masking execution as undefined behaviour, so changing MXCSR inside ordinary Rust and continuing tests is not accepted evidence.
