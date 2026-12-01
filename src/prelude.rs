//! The common path in one import: build a layered stack, enumerate its guided
//! modes at one wavelength, and read effective indices and power-normalised
//! fields.
//!
//! ```
//! use lamina_mode::prelude::*;
//! ```
//!
//! Everything else in lamina-core, lamina-units and lamina-materials is
//! reachable through [`crate::core`], [`crate::units`] and
//! [`crate::materials`].

pub use crate::core::{Constant, FieldSampling, Polarisation, Scatter2, Stack};
#[cfg(feature = "materials")]
pub use crate::materials::{Sellmeier, SellmeierTerm, Tabulated};
pub use crate::units::Length;
pub use crate::{
    AnalyticAssumption, Complex, EnumerationError, GuidedBasis, GuidedDirection, GuidedGap,
    GuidedLimit, GuidedPowerNormalization, GuidedWindow, ModeFields, ModeLabel,
    enumerate_guided_modes,
};
