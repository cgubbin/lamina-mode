# Design

## Context

See proposal.md. Pinned core71598b0, mode6b9b783 and Green3301acf sources have no production Rayon paths in the inspected files. External consumers can nevertheless invoke public computations on existing Rayon threads. lamina-py exposes both pyfunctions and numerical pymethods, so guarding only enumerate_guided_modes or module initialisation is insufficient.

Authoritative compiler constraint: https://doc.rust-lang.org/stable/core/arch/x86_64/fn._mm_setcsr.html states that nondefault masking/rounding/DAZ flags are incompatible with Rust's assumptions. This creates a real boundary-design requirement; an ordinary unsafe intrinsic plus Rust RAII is not by itself a demonstrated valid FFI solution. Test setup must not create undefined behaviour and then infer correctness from passing results.

## Goals / Non-Goals

Goals: reproducibility under foreign FTZ/DAZ controls, exact restoration, worker coverage and a qualified Python patch release.

Non-goals: change physics, flush tiny values deliberately, claim bitwise equivalence across different processors/builds, install global Rayon startup handlers, add Meep or new production parallelism, or promise cleanup after process abort/termination.

## Decisions

- Use the requested save/default/restore semantics. The computation baseline is round-to-nearest, gradual underflow and masked exceptions; restore the complete saved MXCSR including existing flags. Do not infer that toggling FTZ/DAZ alone repairs a caller with nondefault rounding/masks.
- Establish a minimal native/assembly foreign-entry boundary before ordinary Rust numerical work; use scoped thread-affine ownership inside supported execution and a compiler-reviewed exit path before returning to a foreign nondefault environment. Boundary proof is a hard gate before production instrumentation. Verify both compiler versions and optimized assembly. Do not claim all public Rust callers can legally execute arbitrary Rust under DAZ; specify how the qualified entry boundary is reached before such execution.
- Qualify native x86-64 first. Inspect the actual wheel platform matrix and provide the corresponding AArch64 control implementation/qualification if required by that matrix; no silent no-op presented as protection. x87 or optional extended-precision consumers require an explicit audit rather than assuming MXCSR controls them.
- Inventory numerical constructors, evaluators, material sampling, fields, derivatives, observables, records-to-physical conversions, Python methods and public numerical helpers. Data-only getters need not write control registers. Each entry gets a recorded guard/delegation rationale. Internal unchecked implementations may avoid repeated guard cost only if every public route is covered and visibility prevents bypass.
- Preserve worker settings per task, including tasks on pre-existing external pools. Do not use a thread-start hook as the sole safeguard. Thread-affine guards must not implement Send/Sync. Nested scopes restore their immediate prior state.
- Restoration on unwinding applies to supported unwinding ABIs. Never unwind through an ordinary C ABI boundary; catch within the supported Rust region and translate at Python boundaries. panic=abort has no return/unwind cleanup guarantee.
- Native harness sets modes and calls the boundary; sensitive arithmetic uses runtime operands to prevent folding. Compare bits/integers while foreign state is active. Include four FTZ/DAZ combinations, subnormal inputs (DAZ), subnormal outputs (FTZ), physical evanescent tails, derivatives where meaningful, errors, nested calls and controlled panic. A deliberately unguarded native negative control must show sensitivity.
- Benchmark empty boundary, nested guard and representative cheap/expensive calls against an IEEE baseline. Report nanoseconds/call, distributions, percent cost, compiler flags and hardware. Do not assert negligible cost in advance, especially for public scalar arithmetic helpers.

## Risks / Trade-offs

- Compiler assumptions invalidate naive RAII -> first task must establish a valid native boundary and exact scope of Rust guarantees; stop for review if impossible with existing public signatures.
- Wide public API creates missed entrypoints -> durable inventory plus representative direct-Rust and Python tests; do not silently narrow to Python solvers.
- Alternate scalar backends or architectures use other controls -> inspect concrete feature and platform matrix and qualify explicitly.
- Caller callbacks can change state -> establish and test callback re-entry semantics; do not assert isolation persists after arbitrary foreign code changes controls without restoring them.

## Migration Plan

No production code yet. After the boundary gate, use isolated core/mode/Green branches with minimal shared ownership justified by these consumers. Preserve current MSRV and numerical APIs. Qualify dependency releases as needed, then lamina-py's patch release through existing maintainer and publication gates. No merge or release bypass.

## Approved boundary clarification — 8 December 2026

The user approved: guarantee save/default/restore at Python/native and worker boundaries; document the IEEE-environment precondition for ordinary Rust callers. Do not claim that a safe Rust method repairs arbitrary Rust execution already under forbidden DAZ controls. This supersedes broader wording about supporting nondefault ordinary Rust entry. Audit public Rust numerical routes to identify delegation and document their precondition, without introducing per-arithmetic register writes. The native trampoline must establish the default before invoking PyO3-generated Rust and must restore only after Rust has returned. Tests invoke it from native code. Python module initialisation, numerical functions, methods and properties need an explicit coverage inventory. Panic translation stays within Rust/PyO3; no unwinding through a plain C ABI.

## Coordinated release versioning

The floating-point boundary alone is Python patch-compatible. The jointly requested coupled modal-basis addition extends the exhaustively matchable Rust ModalBasisError enum, requiring a Rust minor version. Prepare mode/Python0.5.0 under the existing repository rule that these versions agree; do not claim a Rust patch-compatible change. Core0.2.7 is the accepted numerical prerequisite. The versioned candidates still require maintainer acceptance and exact-head release/archive/compiler/clean-wheel qualification. No separate intermediate floating-point release is intended.
