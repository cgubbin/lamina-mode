//! Native module for the `lamina` Python package.
//!
//! Inputs and results cross the boundary in their serialised form (see
//! [`records`]). The Python package builds typed results with numpy arrays
//! from that form, so the canonical serialisation, its schema checks and its
//! hashes live in one place.
use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

mod accuracy;
mod basis;
mod continuation;
mod integrals;
mod materials;
mod pair;
mod records;
mod refinement;
mod sens;
mod solve;
mod tabulated;
mod track;

use lamina_mode::Complex;
use records as rec;
use solve::Failure;

create_exception!(
    _native,
    LaminaError,
    PyException,
    "Base class for lamina failures."
);
create_exception!(
    _native,
    SchemaError,
    PyValueError,
    "A serialised record failed its schema checks."
);
create_exception!(
    _native,
    InvalidInput,
    PyValueError,
    "An input failed validation."
);
create_exception!(
    _native,
    UnsupportedTermination,
    InvalidInput,
    "A side's termination is not supported by the requested operation."
);
create_exception!(
    _native,
    EnumerationFailed,
    LaminaError,
    "Guided-mode enumeration failed."
);
create_exception!(
    _native,
    FieldsFailed,
    LaminaError,
    "Field recovery or power normalisation failed."
);
create_exception!(
    _native,
    DerivativesFailed,
    LaminaError,
    "Local derivative evaluation failed."
);
create_exception!(
    _native,
    RefinementFailed,
    LaminaError,
    "Physical beta refinement failed; source basis is unchanged."
);
create_exception!(
    _native,
    AccuracyUnavailable,
    LaminaError,
    "Requested coordinate accuracy is unresolved or unavailable."
);
create_exception!(
    _native,
    IntegrationFailed,
    LaminaError,
    "A pairing integral exceeded its accuracy or sampling budget."
);

fn raise(failure: Failure) -> PyErr {
    match failure {
        Failure::Invalid(m) => InvalidInput::new_err(m),
        Failure::Unsupported(m) => UnsupportedTermination::new_err(m),
        Failure::Enumeration(m) => EnumerationFailed::new_err(m),
        Failure::Fields(m) => FieldsFailed::new_err(m),
        Failure::Derivatives(m) => DerivativesFailed::new_err(m),
        Failure::Integration(m) => IntegrationFailed::new_err(m),
        Failure::BasisPostprocessing { report, input } => Python::attach(|py| {
            let error = if matches!(
                report.cause.as_ref(),
                lamina_mode::ModalBasisError::Quadrature
                    | lamina_mode::ModalBasisError::TailSingular { .. }
            ) {
                IntegrationFailed::new_err(report.to_string())
            } else {
                FieldsFailed::new_err(report.to_string())
            };
            let partial = Py::new(py, NativePartialModalBasis { report, input })?;
            error.value(py).setattr("partial_basis", partial)?;
            Ok::<_, PyErr>(error)
        })
        .unwrap_or_else(|error| error),
    }
}

fn json<R: rec::Record>(record: &R) -> PyResult<String> {
    rec::to_canonical(record).map_err(SchemaError::new_err)
}

/// Positions in metres from little-endian float64 bytes.
fn positions(bytes: &[u8]) -> PyResult<Vec<f64>> {
    if !bytes.len().is_multiple_of(8) {
        return Err(InvalidInput::new_err("z must be float64"));
    }
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| f64::from_le_bytes(*b))
        .collect())
}

fn parameter(json: &str) -> PyResult<rec::Parameter> {
    serde_json::from_str(json).map_err(|e| InvalidInput::new_err(format!("parameter: {e}")))
}

/// An enumerated basis whose accepted points stay available for sampling.
#[pyclass(frozen, module = "lamina._native")]
struct NativeBasis {
    solved: solve::Solved,
}

#[pymethods]
impl NativeBasis {
    fn refine_beta(
        &self,
        py: Python<'_>,
        mode_index: usize,
        relative_tolerance: f64,
        absolute_tolerance_rad_per_m: f64,
        matching_z_m: Option<f64>,
        max_updates: usize,
    ) -> PyResult<String> {
        let point = self
            .solved
            .basis
            .modes
            .get(mode_index)
            .ok_or_else(|| InvalidInput::new_err("mode index out of range"))?;
        let record = py
            .detach(|| {
                refinement::record(
                    point,
                    &self.solved.record.input_hash,
                    &self.solved.record.assumption,
                    mode_index,
                    refinement::Controls {
                        relative: relative_tolerance,
                        absolute: absolute_tolerance_rad_per_m,
                        matching: matching_z_m,
                        max_updates,
                    },
                )
            })
            .map_err(|e| {
                if matches!(
                    e.cause,
                    lamina_mode::PhysicalBetaRefinementError::InvalidSettings
                ) {
                    InvalidInput::new_err(e.to_string())
                } else {
                    RefinementFailed::new_err(format!("{e}: {:?}", e.cause))
                }
            })?;
        json(&record)
    }
    fn beta_accuracy(
        &self,
        py: Python<'_>,
        mode_index: usize,
        relative_tolerance: f64,
        absolute_tolerance_rad_per_m: f64,
    ) -> PyResult<String> {
        let point = self
            .solved
            .basis
            .modes
            .get(mode_index)
            .ok_or_else(|| InvalidInput::new_err("mode index out of range"))?;
        let record = py
            .detach(|| {
                accuracy::record(
                    point,
                    &self.solved.record.input_hash,
                    &self.solved.record.assumption,
                    mode_index,
                    relative_tolerance,
                    absolute_tolerance_rad_per_m,
                )
            })
            .map_err(|e| {
                if matches!(e, lamina_mode::BetaAccuracyError::InvalidSettings) {
                    InvalidInput::new_err(e.to_string())
                } else {
                    AccuracyUnavailable::new_err(format!("{e}: {e:?}"))
                }
            })?;
        json(&record)
    }

    /// Canonical serialised basis.
    fn record_json(&self) -> PyResult<String> {
        json(&self.solved.record)
    }

    /// Unit-power fields of one mode at the given z positions (m), serialised.
    /// A sample on an interface takes the limit from `side` ("+z" or "-z").
    #[pyo3(signature = (mode_index, z_m, side="+z"))]
    fn sample_fields(
        &self,
        py: Python<'_>,
        mode_index: usize,
        z_m: Vec<f64>,
        side: &str,
    ) -> PyResult<String> {
        let side = solve::Side::parse(side).map_err(raise)?;
        let record = py
            .detach(|| solve::profile(&self.solved, mode_index, &z_m, side))
            .map_err(raise)?;
        json(&record)
    }

    /// Unit-power E (V/m) and H (A/m) of `modes` at z (little-endian float64
    /// bytes, m), as two little-endian complex128 buffers of shape
    /// (modes, samples, 3).
    #[pyo3(signature = (modes, z_bytes, side="+z"))]
    fn field_arrays<'py>(
        &self,
        py: Python<'py>,
        modes: Vec<usize>,
        z_bytes: &[u8],
        side: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let side = solve::Side::parse(side).map_err(raise)?;
        let z_m = positions(z_bytes)?;
        let (e, h) = py
            .detach(|| solve::field_arrays(&self.solved, &modes, &z_m, side))
            .map_err(raise)?;
        Ok((PyBytes::new(py, &e), PyBytes::new(py, &h)))
    }

    /// Total sensitivity of one mode to a serialised parameter: dβ/dp, unit-power
    /// fields and their derivatives at z (m), and regional power fractions.
    #[pyo3(signature = (mode_index, parameter_json, z_m, frame))]
    fn sensitivity(
        &self,
        py: Python<'_>,
        mode_index: usize,
        parameter_json: &str,
        z_m: Vec<f64>,
        frame: &str,
    ) -> PyResult<String> {
        let parameter = parameter(parameter_json)?;
        let frame: rec::Frame = serde_json::from_value(serde_json::Value::String(frame.to_owned()))
            .map_err(|e| InvalidInput::new_err(format!("frame: {e}")))?;
        let record = py
            .detach(|| sens::sensitivity(&self.solved, mode_index, parameter, &z_m, frame))
            .map_err(raise)?;
        json(&record)
    }

    /// Closed-form region integrals of serialised forms of two unit-power
    /// modes, serialised.
    fn field_integrals(
        &self,
        py: Python<'_>,
        first_mode: usize,
        second_mode: usize,
        forms_json: &str,
    ) -> PyResult<String> {
        let record = py
            .detach(|| {
                integrals::field_integrals(&self.solved, first_mode, second_mode, forms_json)
            })
            .map_err(raise)?;
        json(&record)
    }

    /// Continue one mode over wavelengths (m) with the ladder radius, capped
    /// by `radius` (native chart units), as JSON.
    #[pyo3(signature = (mode_index, wavelengths_m, radius=1.0))]
    fn continue_mode(
        &self,
        py: Python<'_>,
        mode_index: usize,
        wavelengths_m: Vec<f64>,
        radius: f64,
    ) -> PyResult<String> {
        let result = py
            .detach(|| {
                continuation::continue_mode(&self.solved, mode_index, &wavelengths_m, radius)
            })
            .map_err(raise)?;
        serde_json::to_string(&result).map_err(|e| SchemaError::new_err(e.to_string()))
    }

    /// The certified group index of one mode, serialised.
    fn group_index(&self, py: Python<'_>, mode_index: usize, tolerance: f64) -> PyResult<String> {
        let record = py
            .detach(|| sens::group_index(&self.solved, mode_index, tolerance))
            .map_err(raise)?;
        json(&record)
    }

    /// Perturbation matrix and coupling coefficients of the basis along a
    /// serialised fixed-wavelength parameter, serialised.
    #[pyo3(signature = (parameter_json, gap_rad_per_m=None))]
    fn local_coupling(
        &self,
        py: Python<'_>,
        parameter_json: &str,
        gap_rad_per_m: Option<f64>,
    ) -> PyResult<String> {
        let parameter = parameter(parameter_json)?;
        let record = py
            .detach(|| pair::local_coupling(&self.solved, parameter, gap_rad_per_m))
            .map_err(raise)?;
        json(&record)
    }

    /// Project a supplied field onto the basis, serialised. `field(z_m, side)`
    /// returns twelve floats: Re E, Im E (V/m), Re H, Im H (A/m), each (x, y, z).
    /// It runs with the GIL held.
    #[pyo3(signature = (field, support_m, interfaces_m, origin_m, rank_rtol, field_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn project_field(
        &self,
        field: Bound<'_, PyAny>,
        support_m: [f64; 2],
        interfaces_m: Vec<f64>,
        origin_m: f64,
        rank_rtol: f64,
        field_id: Option<String>,
    ) -> PyResult<String> {
        let sample = python_sampler(&field);
        let request = pair::ProjectionRequest {
            support_m,
            interfaces_m: &interfaces_m,
            origin_m,
            rank_rtol,
            field_id,
        };
        match pair::project(&self.solved, request, &sample) {
            Ok(record) => json(&record),
            Err(pair::ProjectionFailure::Failure(f)) => Err(raise(f)),
            Err(pair::ProjectionFailure::Raised(e)) => Err(e),
        }
    }

    /// Project tabulated data (positions or cell edges in m; E and H as
    /// little-endian complex128 bytes of shape (n, 3)) under a declared
    /// reconstruction `rule`, serialised.
    #[pyo3(signature = (rule, coordinates_m, electric, magnetic, origin_m, rank_rtol, field_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn project_tabulated(
        &self,
        py: Python<'_>,
        rule: &str,
        coordinates_m: Vec<f64>,
        electric: &[u8],
        magnetic: &[u8],
        origin_m: f64,
        rank_rtol: f64,
        field_id: Option<String>,
    ) -> PyResult<String> {
        let request = tabulated::TabulatedRequest {
            rule,
            coordinates_m: &coordinates_m,
            electric,
            magnetic,
            origin_m,
            rank_rtol,
            field_id,
        };
        let record = py
            .detach(|| tabulated::guided(&self.solved, request))
            .map_err(raise)?;
        json(&record)
    }

    /// Local characteristic partials and implicit slopes of one mode, serialised.
    fn local_derivatives(
        &self,
        py: Python<'_>,
        mode_index: usize,
        thickness_layers: Vec<usize>,
    ) -> PyResult<String> {
        let record = py
            .detach(|| solve::derivatives(&self.solved, mode_index, &thickness_layers))
            .map_err(raise)?;
        json(&record)
    }
}

/// A per-point sampler over a Python callable returning twelve floats:
/// Re E, Im E (V/m), Re H, Im H (A/m), each (x, y, z).
fn python_sampler<'a, 'py>(
    field: &'a Bound<'py, PyAny>,
) -> impl Fn(f64, &'static str) -> Result<[Complex; 6], pair::SampleError> + 'a {
    move |z_m: f64, side: &'static str| {
        let values: Vec<f64> = field
            .py()
            .import("lamina._native")
            .and_then(|m| m.getattr("_with_ieee"))
            .and_then(|boundary| boundary.call1((field, (z_m, side), field.py().None())))
            .and_then(|v| v.extract())
            .map_err(pair::SampleError::Raised)?;
        if values.len() != 12 {
            return Err(pair::SampleError::Invalid(format!(
                "the field sampler must return 12 values, got {}",
                values.len()
            )));
        }
        Ok(std::array::from_fn(|k| {
            let (part, component) = (k / 3, k % 3);
            let (re, im) = if part == 0 {
                (values[component], values[3 + component])
            } else {
                (values[6 + component], values[9 + component])
            };
            Complex::new(re, im)
        }))
    }
}

/// A solved modal basis whose modes stay available for sampling and pairing.
#[pyclass(frozen, module = "lamina._native")]
struct NativeModalBasis {
    solved: basis::SolvedBasis,
}

#[pymethods]
impl NativeModalBasis {
    fn refine_beta(
        &self,
        py: Python<'_>,
        mode_index: usize,
        relative_tolerance: f64,
        absolute_tolerance_rad_per_m: f64,
        matching_z_m: Option<f64>,
        max_updates: usize,
    ) -> PyResult<String> {
        let point = self
            .solved
            .basis
            .modes
            .get(mode_index)
            .map(|m| &m.point)
            .ok_or_else(|| InvalidInput::new_err("mode index out of range"))?;
        let record = py
            .detach(|| {
                refinement::record(
                    point,
                    &self.solved.record.input_hash,
                    &self.solved.record.assumption,
                    mode_index,
                    refinement::Controls {
                        relative: relative_tolerance,
                        absolute: absolute_tolerance_rad_per_m,
                        matching: matching_z_m,
                        max_updates,
                    },
                )
            })
            .map_err(|e| {
                if matches!(
                    e.cause,
                    lamina_mode::PhysicalBetaRefinementError::InvalidSettings
                ) {
                    InvalidInput::new_err(e.to_string())
                } else {
                    RefinementFailed::new_err(format!("{e}: {:?}", e.cause))
                }
            })?;
        json(&record)
    }
    fn beta_accuracy(
        &self,
        py: Python<'_>,
        mode_index: usize,
        relative_tolerance: f64,
        absolute_tolerance_rad_per_m: f64,
    ) -> PyResult<String> {
        let point = self
            .solved
            .basis
            .modes
            .get(mode_index)
            .map(|m| &m.point)
            .ok_or_else(|| InvalidInput::new_err("mode index out of range"))?;
        let record = py
            .detach(|| {
                accuracy::record(
                    point,
                    &self.solved.record.input_hash,
                    &self.solved.record.assumption,
                    mode_index,
                    relative_tolerance,
                    absolute_tolerance_rad_per_m,
                )
            })
            .map_err(|e| {
                if matches!(e, lamina_mode::BetaAccuracyError::InvalidSettings) {
                    InvalidInput::new_err(e.to_string())
                } else {
                    AccuracyUnavailable::new_err(format!("{e}: {e:?}"))
                }
            })?;
        json(&record)
    }

    /// Canonical serialised basis.
    fn record_json(&self) -> PyResult<String> {
        json(&self.solved.record)
    }

    /// Normalised fields of one mode at the given z positions (m), serialised.
    /// A sample on an interface takes the limit from `side` ("+z" or "-z").
    #[pyo3(signature = (mode_index, z_m, side="+z"))]
    fn profile(
        &self,
        py: Python<'_>,
        mode_index: usize,
        z_m: Vec<f64>,
        side: &str,
    ) -> PyResult<String> {
        let side = solve::Side::parse(side).map_err(raise)?;
        let record = py
            .detach(|| basis::profile(&self.solved, mode_index, &z_m, side))
            .map_err(raise)?;
        json(&record)
    }

    /// Normalised E (V/m) and H (A/m) of `modes` at z, as for
    /// `NativeBasis.field_arrays`.
    #[pyo3(signature = (modes, z_bytes, side="+z"))]
    fn field_arrays<'py>(
        &self,
        py: Python<'py>,
        modes: Vec<usize>,
        z_bytes: &[u8],
        side: &str,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let side = solve::Side::parse(side).map_err(raise)?;
        let z_m = positions(z_bytes)?;
        let (e, h) = py
            .detach(|| basis::field_arrays(&self.solved, &modes, &z_m, side))
            .map_err(raise)?;
        Ok((PyBytes::new(py, &e), PyBytes::new(py, &h)))
    }

    /// Closed-form region integrals of serialised forms of two basis modes at
    /// the basis's own normalisation, serialised.
    fn field_integrals(
        &self,
        py: Python<'_>,
        first_mode: usize,
        second_mode: usize,
        forms_json: &str,
    ) -> PyResult<String> {
        let record = py
            .detach(|| {
                integrals::modal_field_integrals(&self.solved, first_mode, second_mode, forms_json)
            })
            .map_err(raise)?;
        json(&record)
    }

    /// The local coupling of the basis along a parameter, serialised.
    #[pyo3(signature = (parameter_json, gap_rad_per_m=None))]
    fn local_coupling(
        &self,
        py: Python<'_>,
        parameter_json: &str,
        gap_rad_per_m: Option<f64>,
    ) -> PyResult<String> {
        let parameter = parameter(parameter_json)?;
        let record = py
            .detach(|| basis::local_coupling(&self.solved, parameter, gap_rad_per_m))
            .map_err(raise)?;
        json(&record)
    }

    /// Project a supplied field onto the basis, serialised. `field(z_m, side)`
    /// returns twelve floats as for `NativeBasis.project_field`; `exterior_json`
    /// holds the left and right continuations. It runs with the GIL held.
    #[pyo3(signature = (field, support_m, interfaces_m, origin_m, rank_rtol, exterior_json, field_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn project_field(
        &self,
        field: Bound<'_, PyAny>,
        support_m: [f64; 2],
        interfaces_m: Vec<f64>,
        origin_m: f64,
        rank_rtol: f64,
        exterior_json: &str,
        field_id: Option<String>,
    ) -> PyResult<String> {
        let exterior: [Vec<rec::ExteriorWave>; 2] = serde_json::from_str(exterior_json)
            .map_err(|e| InvalidInput::new_err(format!("exterior: {e}")))?;
        let sample = python_sampler(&field);
        let request = basis::BasisProjectionRequest {
            support_m,
            interfaces_m: &interfaces_m,
            origin_m,
            rank_rtol,
            field_id,
            exterior,
        };
        match basis::project(&self.solved, request, &sample) {
            Ok(record) => json(&record),
            Err(pair::ProjectionFailure::Failure(f)) => Err(raise(f)),
            Err(pair::ProjectionFailure::Raised(e)) => Err(e),
        }
    }

    /// Project tabulated data (positions or cell edges in m; E and H as
    /// little-endian complex128 bytes of shape (n, 3)) under a declared
    /// reconstruction `rule`, serialised.
    #[pyo3(signature = (rule, coordinates_m, electric, magnetic, origin_m, rank_rtol, field_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn project_tabulated(
        &self,
        py: Python<'_>,
        rule: &str,
        coordinates_m: Vec<f64>,
        electric: &[u8],
        magnetic: &[u8],
        origin_m: f64,
        rank_rtol: f64,
        field_id: Option<String>,
    ) -> PyResult<String> {
        let request = tabulated::TabulatedRequest {
            rule,
            coordinates_m: &coordinates_m,
            electric,
            magnetic,
            origin_m,
            rank_rtol,
            field_id,
        };
        let record = py
            .detach(|| tabulated::modal(&self.solved, request))
            .map_err(raise)?;
        json(&record)
    }
}

/// Accepted points retained independently of failed coupled postprocessing.
#[pyclass(frozen, module = "lamina._native")]
struct NativePartialModalBasis {
    report: Box<lamina_mode::BasisPostprocessingFailure>,
    input: Box<rec::ModalBasisInput>,
}
#[pymethods]
impl NativePartialModalBasis {
    fn metadata_json(&self) -> PyResult<String> {
        let modes=self.report.accepted.iter().enumerate().map(|(index,p)|{
            let b=p.physical_coordinate();let k=self.report.request.k0_cm();
            serde_json::json!({"index":index,"beta_rad_per_m":[b.re/solve::M_PER_CM,b.im/solve::M_PER_CM],
                "n_eff":[b.re/k,b.im/k],"source_backend":p.backend(),"residual":p.evidence().value.norm(),
                "exterior_kappa_rad_per_m":p.signature().ok().map(|sig|[sig.left,sig.right].map(|v|v.map(|v|[v.re/solve::M_PER_CM,v.im/solve::M_PER_CM])))})
        }).collect::<Vec<_>>();
        serde_json::to_string(&serde_json::json!({"expected":self.report.expected,"found":modes.len(),"modes":modes,
            "discovery_complete":self.report.discovery_complete(),"normalisation_available":false,
            "failure":format!("{:?}",self.report.cause),"field_characteristic_limit":self.report.request.recovery.characteristic_limit}))
            .map_err(|error|SchemaError::new_err(error.to_string()))
    }
    #[pyo3(signature=(modes,z_bytes,side="+z",amplitude=(1.0,0.0),characteristic_limit=None))]
    fn field_arrays<'py>(
        &self,
        py: Python<'py>,
        modes: Vec<usize>,
        z_bytes: &[u8],
        side: &str,
        amplitude: (f64, f64),
        characteristic_limit: Option<f64>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let side = solve::Side::parse(side).map_err(raise)?;
        let z = positions(z_bytes)?;
        let (e, h) = py
            .detach(|| {
                basis::partial_field_arrays(
                    &self.report,
                    &self.input,
                    &modes,
                    &z,
                    side,
                    Complex::new(amplitude.0, amplitude.1),
                    characteristic_limit,
                )
            })
            .map_err(raise)?;
        Ok((PyBytes::new(py, &e), PyBytes::new(py, &h)))
    }
}

/// Solve a serialised modal basis input. Returns the native basis.
#[pyfunction]
fn modal_basis(py: Python<'_>, input_json: &str) -> PyResult<NativeModalBasis> {
    let (input, _) =
        rec::canonicalise::<rec::ModalBasisInput>(input_json).map_err(SchemaError::new_err)?;
    let solved = py.detach(|| basis::solve(input)).map_err(raise)?;
    Ok(NativeModalBasis { solved })
}

/// Pairing matrices between two modal bases, serialised.
#[pyfunction]
fn basis_pairing(
    py: Python<'_>,
    first: PyRef<'_, NativeModalBasis>,
    second: PyRef<'_, NativeModalBasis>,
    origins_m: [f64; 2],
) -> PyResult<String> {
    let (a, b) = (&first.solved, &second.solved);
    let record = py
        .detach(|| basis::pairing(a, b, origins_m))
        .map_err(raise)?;
    json(&record)
}

/// The chart window covering a β rectangle on stated sheets, as
/// `([re, im], extra_area_rad2_per_m2)`.
#[pyfunction]
fn chart_window_covering(
    stack_json: &str,
    wavelength_m: f64,
    beta_rect_rad_per_m: [[f64; 2]; 2],
    sheets: [Option<String>; 2],
) -> PyResult<([[f64; 2]; 2], f64)> {
    let spec: rec::Stack =
        serde_json::from_str(stack_json).map_err(|e| SchemaError::new_err(e.to_string()))?;
    basis::covering(spec, wavelength_m, beta_rect_rad_per_m, sheets).map_err(raise)
}

/// Validate and normalise a serialised modal basis input without solving it.
#[pyfunction]
fn normalise_modal_basis_input(input_json: &str) -> PyResult<String> {
    let (input, _) =
        rec::canonicalise::<rec::ModalBasisInput>(input_json).map_err(SchemaError::new_err)?;
    json(&basis::normalise(input).map_err(raise)?)
}

/// Overlap correspondences from `previous` to `next` (one wavelength),
/// breaking ties with predictions along a serialised parameter stepped by
/// `increment` (SI), as JSON.
#[pyfunction]
#[pyo3(signature = (previous, next, parameter_json, increment, origins_m, minimum_overlap_w_per_m, ambiguity_margin))]
#[allow(clippy::too_many_arguments)]
fn match_guided(
    py: Python<'_>,
    previous: PyRef<'_, NativeBasis>,
    next: PyRef<'_, NativeBasis>,
    parameter_json: Option<&str>,
    increment: f64,
    origins_m: [f64; 2],
    minimum_overlap_w_per_m: f64,
    ambiguity_margin: f64,
) -> PyResult<String> {
    let parameter = parameter_json.map(parameter).transpose()?;
    let (a, b) = (&previous.solved, &next.solved);
    let result = py
        .detach(|| {
            track::match_bases(
                a,
                b,
                parameter,
                increment,
                origins_m,
                minimum_overlap_w_per_m,
                ambiguity_margin,
            )
        })
        .map_err(raise)?;
    serde_json::to_string(&result).map_err(|e| SchemaError::new_err(e.to_string()))
}

/// Power overlap of two modes, serialised.
#[pyfunction]
fn power_overlap(
    py: Python<'_>,
    first: PyRef<'_, NativeBasis>,
    first_mode: usize,
    second: PyRef<'_, NativeBasis>,
    second_mode: usize,
    origins_m: [f64; 2],
) -> PyResult<String> {
    let (a, b) = (&first.solved, &second.solved);
    let record = py
        .detach(|| pair::power_overlap(a, first_mode, b, second_mode, origins_m))
        .map_err(raise)?;
    json(&record)
}

/// Derivative of the power overlap of two modes along one serialised
/// parameter per side (None holds that side fixed), serialised.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn power_overlap_sensitivity(
    py: Python<'_>,
    first: PyRef<'_, NativeBasis>,
    first_mode: usize,
    second: PyRef<'_, NativeBasis>,
    second_mode: usize,
    first_parameter_json: Option<&str>,
    second_parameter_json: Option<&str>,
    origins_m: [f64; 2],
) -> PyResult<String> {
    let first_parameter = first_parameter_json.map(parameter).transpose()?;
    let second_parameter = second_parameter_json.map(parameter).transpose()?;
    let (a, b) = (&first.solved, &second.solved);
    let record = py
        .detach(|| {
            pair::overlap_sensitivity(
                a,
                first_mode,
                b,
                second_mode,
                first_parameter,
                second_parameter,
                origins_m,
            )
        })
        .map_err(raise)?;
    json(&record)
}

/// Reciprocity flux of two modes, serialised.
#[pyfunction]
fn reciprocity(
    py: Python<'_>,
    first: PyRef<'_, NativeBasis>,
    first_mode: usize,
    second: PyRef<'_, NativeBasis>,
    second_mode: usize,
    origins_m: [f64; 2],
) -> PyResult<String> {
    let (a, b) = (&first.solved, &second.solved);
    let record = py
        .detach(|| pair::reciprocity(a, first_mode, b, second_mode, origins_m))
        .map_err(raise)?;
    json(&record)
}

/// Enumerate guided modes for a serialised input. Returns the native basis.
#[pyfunction]
fn enumerate_guided_modes(py: Python<'_>, input_json: &str) -> PyResult<NativeBasis> {
    let (input, _) =
        rec::canonicalise::<rec::GuidedInput>(input_json).map_err(SchemaError::new_err)?;
    let solved = py.detach(|| solve::enumerate(input)).map_err(raise)?;
    Ok(NativeBasis { solved })
}

/// Canonical form and digest of a serialised record of the named kind.
fn canonical(kind: &str, json: &str) -> PyResult<(String, String)> {
    fn go<R: rec::Record>(json: &str) -> Result<(String, String), String> {
        let (record, canonical) = rec::canonicalise::<R>(json)?;
        Ok((canonical, rec::digest(&record)?))
    }
    match kind {
        "guided_input" => go::<rec::GuidedInput>(json),
        "guided_basis" => go::<rec::GuidedBasis>(json),
        "guided_profile" => go::<rec::GuidedProfile>(json),
        "local_derivatives" => go::<rec::LocalDerivatives>(json),
        "guided_sensitivity" => go::<rec::GuidedSensitivity>(json),
        "group_index" => go::<rec::GroupIndex>(json),
        "beta_accuracy" => go::<rec::BetaAccuracy>(json),
        "physical_beta_refinement" => go::<rec::PhysicalBetaRefinement>(json),
        "field_integrals" => go::<rec::FieldIntegrals>(json),
        "guided_power_overlap" => go::<rec::PowerOverlap>(json),
        "guided_overlap_sensitivity" => go::<rec::OverlapSensitivity>(json),
        "guided_reciprocity" => go::<rec::Reciprocity>(json),
        "guided_local_coupling" => go::<rec::LocalCoupling>(json),
        "guided_projection" => go::<rec::FieldProjection>(json),
        "modal_basis_input" => go::<rec::ModalBasisInput>(json),
        "modal_basis" => go::<rec::ModalBasis>(json),
        "modal_profile" => go::<rec::ModalProfile>(json),
        "basis_pairing" => go::<rec::BasisPairing>(json),
        "basis_projection" => go::<rec::BasisProjection>(json),
        "basis_local_coupling" => go::<rec::BasisLocalCoupling>(json),
        other => Err(format!("unknown record kind {other:?}")),
    }
    .map_err(SchemaError::new_err)
}

/// Check a serialised record of the given kind and return its canonical form.
#[pyfunction]
fn canonical_json(kind: &str, json: &str) -> PyResult<String> {
    Ok(canonical(kind, json)?.0)
}

/// SHA-256 (hex) of a record's canonical form.
#[pyfunction]
fn canonical_hash(kind: &str, json: &str) -> PyResult<String> {
    Ok(canonical(kind, json)?.1)
}

/// Validate and normalise a serialised input without solving it.
#[pyfunction]
fn normalise_input(input_json: &str) -> PyResult<String> {
    let (input, _) =
        rec::canonicalise::<rec::GuidedInput>(input_json).map_err(SchemaError::new_err)?;
    json(&solve::normalise(input).map_err(raise)?)
}

/// The rotation matrix of intrinsic z-y′-z″ Euler angles (radians), rows first,
/// with exact entries at quarter turns.
#[pyfunction]
fn rotation_from_euler(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
    *lamina_mode::core::Rotation::from_euler(alpha, beta, gamma).matrix()
}

/// Sample existing stack material models in the lab frame at a fixed wavelength.
/// This returns values, not a derivative or a new material/geometry schema.
#[pyfunction]
fn stack_constitutive_tensors(input_json: &str, wavelength_m: f64) -> PyResult<String> {
    solve::finite_positive("wavelength_m", wavelength_m).map_err(raise)?;
    let mut stack: rec::Stack =
        serde_json::from_str(input_json).map_err(|e| SchemaError::new_err(e.to_string()))?;
    solve::normalise_stack(&mut stack, wavelength_m).map_err(raise)?;
    let mut epsilon = Vec::new();
    let mut mu = Vec::new();
    let mut isotropic = Vec::new();
    for (index, material) in std::iter::once(&stack.left)
        .chain(stack.layers.iter().map(|l| &l.material))
        .chain(std::iter::once(&stack.right))
        .enumerate()
    {
        let tensors = materials::stack_frame(&format!("region {index}"), material, wavelength_m)
            .map_err(raise)?;
        epsilon.push(tensors[0].map(|row| row.map(solve::c2)));
        mu.push(tensors[1].map(|row| row.map(solve::c2)));
        isotropic.push(matches!(material, rec::Material::Isotropic { .. }));
    }
    serde_json::to_string(&serde_json::json!({"epsilon":epsilon,"mu":mu,"isotropic":isotropic}))
        .map_err(|e| SchemaError::new_err(e.to_string()))
}

/// The rotation matrix taking the material c axis onto the direction at polar
/// angle `theta` from z and azimuth `phi` from x (radians), rows first.
#[pyfunction]
fn rotation_from_optic_axis(theta: f64, phi: f64) -> [[f64; 3]; 3] {
    *lamina_mode::core::Rotation::from_optic_axis(theta, phi).matrix()
}

/// lamina-mode's default refinement controls, serialised.
#[pyfunction]
fn default_refinement() -> PyResult<String> {
    serde_json::to_string(&solve::default_refinement())
        .map_err(|e| SchemaError::new_err(e.to_string()))
}

/// The definitions every modal basis, profile and basis pairing carries, serialised.
#[pyfunction]
fn definitions() -> PyResult<String> {
    serde_json::to_string(&rec::Definitions::current())
        .map_err(|e| SchemaError::new_err(e.to_string()))
}

/// The conventions every result of this schema version carries, serialised.
#[pyfunction]
fn conventions() -> PyResult<String> {
    serde_json::to_string(&rec::Conventions::current())
        .map_err(|e| SchemaError::new_err(e.to_string()))
}

#[pymodule(name = "_rust_native")]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("SCHEMA_VERSION", rec::SCHEMA_VERSION)?;
    m.add("ASSUMPTION", solve::ASSUMPTION)?;
    m.add("LaminaError", py.get_type::<LaminaError>())?;
    m.add("SchemaError", py.get_type::<SchemaError>())?;
    m.add("InvalidInput", py.get_type::<InvalidInput>())?;
    m.add(
        "UnsupportedTermination",
        py.get_type::<UnsupportedTermination>(),
    )?;
    m.add("EnumerationFailed", py.get_type::<EnumerationFailed>())?;
    m.add("FieldsFailed", py.get_type::<FieldsFailed>())?;
    m.add("DerivativesFailed", py.get_type::<DerivativesFailed>())?;
    m.add("IntegrationFailed", py.get_type::<IntegrationFailed>())?;
    m.add("AccuracyUnavailable", py.get_type::<AccuracyUnavailable>())?;
    m.add("RefinementFailed", py.get_type::<RefinementFailed>())?;
    m.add_class::<NativeBasis>()?;
    m.add_class::<NativeModalBasis>()?;
    m.add_class::<NativePartialModalBasis>()?;
    m.add_function(wrap_pyfunction!(modal_basis, m)?)?;
    m.add_function(wrap_pyfunction!(match_guided, m)?)?;
    m.add_function(wrap_pyfunction!(basis_pairing, m)?)?;
    m.add_function(wrap_pyfunction!(normalise_modal_basis_input, m)?)?;
    m.add_function(wrap_pyfunction!(chart_window_covering, m)?)?;
    m.add_function(wrap_pyfunction!(enumerate_guided_modes, m)?)?;
    m.add_function(wrap_pyfunction!(power_overlap, m)?)?;
    m.add_function(wrap_pyfunction!(power_overlap_sensitivity, m)?)?;
    m.add_function(wrap_pyfunction!(reciprocity, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_json, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_hash, m)?)?;
    m.add_function(wrap_pyfunction!(normalise_input, m)?)?;
    m.add_function(wrap_pyfunction!(default_refinement, m)?)?;
    m.add_function(wrap_pyfunction!(conventions, m)?)?;
    m.add_function(wrap_pyfunction!(definitions, m)?)?;
    m.add_function(wrap_pyfunction!(rotation_from_euler, m)?)?;
    m.add_function(wrap_pyfunction!(rotation_from_optic_axis, m)?)?;
    m.add_function(wrap_pyfunction!(stack_constitutive_tensors, m)?)?;
    Ok(())
}

// No ordinary Rust executes under a foreign floating-point environment.
// This ABI-preserving assembly trampoline enters the native RAII boundary.
unsafe extern "C" {
    fn lamina_fp_init() -> *mut pyo3::ffi::PyObject;
}
/// CPython extension-module entry trampoline.
///
/// # Safety
/// Called through CPython's module-initialisation C ABI with an initialised
/// interpreter and the required interpreter lock held. The native boundary
/// establishes IEEE controls before entering ordinary Rust; callers must not
/// execute ordinary Rust with a nondefault environment to reach this function.
#[unsafe(naked)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyInit__native() -> *mut pyo3::ffi::PyObject {
    #[cfg(target_arch = "x86_64")]
    core::arch::naked_asm!("jmp {entry}", entry = sym lamina_fp_init);
    #[cfg(target_arch = "aarch64")]
    core::arch::naked_asm!("b {entry}", entry = sym lamina_fp_init);
}
