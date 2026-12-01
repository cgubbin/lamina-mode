#![doc = include_str!("../docs/point-solver.md")]
#![doc = include_str!("../docs/modal-transform.md")]
#![allow(dead_code)]

mod analytic;
mod apm;
pub(crate) mod conformal;
mod dispersion;
mod mode;
mod problem;
mod refinement;
mod search;
mod winding;

#[cfg(test)]
mod checked_tests;

/// argloc, re-exported whole (see [`core`]).
pub use argloc;
/// lamina-core, re-exported whole: the exact version this crate was built and
/// validated against. Downstream crates name core items through this path so
/// that only one lamina-core version can be in play.
pub use lamina_core as core;
/// lamina-materials, re-exported whole when the `materials` feature is on.
#[cfg(feature = "materials")]
pub use lamina_materials as materials;
/// lamina-units, re-exported whole (see [`core`]).
pub use lamina_units as units;

pub mod prelude;

/// Physical-input point solvers and owned numerical evidence.
pub mod api;
pub use api::*;
