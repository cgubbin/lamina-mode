# Tasks

## 1. Boundary feasibility and coverage

- [x] 1.1 Establish a compiler-valid x86-64 native-entry/default/restore prototype with native-harness FTZ/DAZ controls; inspect optimized assembly and document supported unwind/ABI behavior. Stop for review if existing public Rust signatures cannot satisfy the requested contract. A naive Rust setcsr test is not completion evidence.
- [x] 1.2 Deliver the public numerical boundary/delegation inventory across core, mode, Green and concrete shared dependencies, including optional scalar features and wheel architectures; identify actual worker paths and document required architecture controls before claiming coverage.

## 2. Guard implementation and entrypoints

- [x] 2.1 Implement the reviewed thread-affine scoped environment primitive and nested restoration tests; validate default execution, complete saved-state restoration and controlled unwind using the native harness and document its safety contract.
- [x] 2.2 Document and test the IEEE precondition for inventoried ordinary Rust core entrypoints and protect qualified foreign-to-core boundaries; qualify subnormal-input/output negative controls, physical tails and default-baseline regressions with tests and API documentation.
- [ ] 2.3 Protect foreign mode/Green numerical boundaries and all Python numerical functions/methods, including conversions before solver execution; verify direct-Rust and clean-wheel bit equality, exceptions, callbacks and nested calls against the coverage inventory.
- [x] 2.4 Qualify worker execution on existing nondefault external pools and each required wheel architecture; verify per-task default state and exact worker restoration on success/error/unwind without installing global pool policies or production parallelism.

## 3. Performance and release

- [x] 3.1 Measure release-build absolute boundary/nested-call overhead and representative end-to-end timings on identified hardware; preserve distributions and document any non-negligible cost without removing required guards.
- [ ] 3.2 Run complete relevant compiler, optional-feature, Rust and clean-wheel gates and prepare source-pinned qualification evidence plus dependency/version changes for the coordinated lamina-py release (Rust/Python 0.5.0); demonstrate published-dependency resolution before the release gate.

## Workflow follow-up

- Proceed through existing maintainer merge/publication gates; verify registry archives, publisher provenance and a fresh public-only lamina-py installation.
- Do not claim the Rust foreign-mode boundary is qualified until task 1.1 has passed review.
