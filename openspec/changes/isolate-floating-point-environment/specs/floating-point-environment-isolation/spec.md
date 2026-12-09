# Floating-point environment isolation

## Purpose

Make Lamina numerical calls independent of supported foreign floating-point control settings while preserving the caller's thread-local environment.

## ADDED Requirements

### Requirement: IEEE numerical execution
Qualified public computational boundaries SHALL run with gradual underflow and the documented default rounding and exception controls. On x86-64 this includes clearing MXCSR FTZ and DAZ. Coverage SHALL include Python/native methods and worker task boundaries, with an explicit inventory and architecture support table. Ordinary Rust callers SHALL retain Rust’s default-environment precondition; foreign-mode compatibility SHALL be guaranteed at qualified native entry boundaries.

#### Scenario: Foreign FTZ and DAZ settings
- **WHEN** an underflow-sensitive calculation is invoked through a qualified boundary with each FTZ/DAZ combination
- **THEN** its finite output bit patterns match the default-environment baseline on the same build and hardware

### Requirement: Exact scoped restoration
A numerical call SHALL restore the saved caller control state on success, errors and supported panic unwinding. Nested calls SHALL restore the enclosing state. Guards SHALL remain on the entering thread and SHALL NOT permanently change process or shared-pool settings.

#### Scenario: Error and unwind
- **WHEN** a controlled numerical operation returns an error or unwinds through its supported boundary
- **THEN** the enclosing harness observes the original saved state, including pre-existing status flags

### Requirement: Worker execution isolation
Numerical work executed on another thread SHALL establish the same IEEE controls on that worker and restore its prior environment before releasing the task. Setting controls only on the submitting thread SHALL NOT count as coverage.

#### Scenario: Existing external worker pool
- **WHEN** tasks execute on workers deliberately configured with FTZ or DAZ before submission
- **THEN** Lamina computes the baseline bit patterns and each worker retains its prior settings afterwards

### Requirement: Compiler valid qualification
Foreign-mode tests SHALL use a native or assembly harness that does not execute ordinary Rust numerical code under controls forbidden by the Rust compiler contract. The boundary implementation SHALL document compiler ordering, supported ABIs and panic behavior. Meep SHALL NOT be a dependency.

#### Scenario: Invalid proposed test harness
- **WHEN** a test would set DAZ in Rust and execute normal Rust before restoring the default environment
- **THEN** that test is rejected as qualification evidence and replaced by a valid native-boundary harness

### Requirement: Measured overhead and qualified release
The change SHALL report absolute per-call guard overhead and end-to-end runtime on identified hardware and release builds. Publication SHALL follow existing compiler, registry and clean-wheel gates, with explicit supported platforms and uncovered cases.

#### Scenario: Patch release
- **WHEN** a lamina-py release is prepared with numerical environment isolation
- **THEN** its evidence includes the tested boundary inventory, worker restoration, underflow negative controls and measured overhead without assuming it is negligible
