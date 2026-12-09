# Floating-point environment

The Python interface evaluates Lamina operations in the default IEEE floating-point environment. On x86-64 it saves MXCSR, disables flush-to-zero and denormals-are-zero, selects round-to-nearest with masked exceptions, and restores the saved register when the operation returns or raises. Subnormal values are retained where the numerical formulation can represent them.

The scope belongs to the calling thread. Nested Lamina operations preserve the enclosing scope. Supplied field callbacks have a separate scope, so changes made by a callback do not affect subsequent Lamina evaluation or array conversion. A callback still owns the correctness of calculations performed inside its own body.

Ordinary Rust callers must enter Lamina with Rust's default floating-point environment. Do not change MXCSR to enable DAZ around ordinary Rust code: that violates the compiler's floating-point assumptions. Foreign entrypoints must establish the default environment before calling Rust and restore their caller's environment afterwards. The Python extension uses a native boundary for this purpose.

These scopes do not configure unrelated persistent numerical worker pools. A foreign worker invoking a protected Python entrypoint receives its own scope. Lamina does not install global thread-pool policies.

Floating-point isolation does not extend the numerical support of an algorithm: overflow, ill-conditioned matching, singular material components and unresolved spectral poles retain their existing diagnostics. It does not promise identical results across different processors, compilers or package versions.
