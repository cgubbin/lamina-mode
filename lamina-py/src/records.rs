//! Versioned serialised inputs/results. Existing records use version 2;
//! the independent beta-accuracy record starts at version 1.
//!
//! Every record names its schema and version and carries the conventions it
//! was produced under. Serialisation is JSON with fields in declaration order,
//! no whitespace and shortest round-trip floats, so equal records serialise to
//! equal bytes and their SHA-256 digests can key caches.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const SCHEMA_VERSION: u32 = 2;

pub const INPUT_SCHEMA: &str = "lamina.guided_input";
pub const BASIS_SCHEMA: &str = "lamina.guided_basis";
pub const PROFILE_SCHEMA: &str = "lamina.guided_profile";
pub const DERIVATIVES_SCHEMA: &str = "lamina.local_derivatives";
pub const SENSITIVITY_SCHEMA: &str = "lamina.guided_sensitivity";
pub const BETA_ACCURACY_SCHEMA: &str = "lamina.beta_accuracy";
pub const GROUP_INDEX_SCHEMA: &str = "lamina.group_index";
pub const POWER_OVERLAP_SCHEMA: &str = "lamina.guided_power_overlap";
pub const OVERLAP_SENSITIVITY_SCHEMA: &str = "lamina.guided_overlap_sensitivity";
pub const RECIPROCITY_SCHEMA: &str = "lamina.guided_reciprocity";
pub const LOCAL_COUPLING_SCHEMA: &str = "lamina.guided_local_coupling";
pub const PROJECTION_SCHEMA: &str = "lamina.guided_projection";
pub const MODAL_BASIS_INPUT_SCHEMA: &str = "lamina.modal_basis_input";
pub const MODAL_BASIS_SCHEMA: &str = "lamina.modal_basis";
pub const MODAL_PROFILE_SCHEMA: &str = "lamina.modal_profile";
pub const BASIS_PAIRING_SCHEMA: &str = "lamina.basis_pairing";
pub const BASIS_PROJECTION_SCHEMA: &str = "lamina.basis_projection";
pub const BASIS_LOCAL_COUPLING_SCHEMA: &str = "lamina.basis_local_coupling";
pub const FIELD_INTEGRALS_SCHEMA: &str = "lamina.field_integrals";

/// The pairing each record kind evaluates. A record's `definition` must equal
/// its kind's, as its conventions must equal the current ones.
pub const POWER_OVERLAP_DEFINITION: &str =
    "(1/4) ∫ (E1 × H2* + E2* × H1) · x dz, linear in the first mode";
pub const OVERLAP_SENSITIVITY_DEFINITION: &str = "d/dp of (1/4) ∫ (E1 × H2* + E2* × H1) · x dz, \
     linear in the first mode, each mode along its own parameter direction";
pub const RECIPROCITY_DEFINITION: &str = "∫ (E1 × H2 − E2 × H1) · x dz, unconjugated";
pub const LOCAL_COUPLING_DEFINITION: &str = "K_ij = (ω ε0 / 4) [∫ (∂ε/∂p) E_i* · E_j dz \
     + Σ_k v_k ((ε_k− − ε_k+) E_i,t* · E_j,t − (1/ε_k− − 1/ε_k+) D_i,z* D_j,z / ε0²)], \
     v_k the velocity of interface k; C_ij = s K_ij / (β_j − β_i), s = +1 forward and −1 backward; \
     row i the receiving mode, column j the differentiated mode";
pub const BASIS_PROJECTION_DEFINITION: &str = "G a = b with G_mn = ⟨f_m, f_n⟩ and \
     b_m = ⟨f_m, F⟩ unconjugated, F the supplied field, continued in a PML and beyond the support \
     by its exterior waves; residual F − Σ a_m f_m over the bounded partition";
pub const BASIS_LOCAL_COUPLING_DEFINITION: &str = "K_mn = (ω ε0 / 4) [∫ Ẽ_m · (∂ε/∂p) E_n dz̃ \
     + Σ_k v_k ((ε_k− − ε_k+) Ẽ_m,t · E_n,t − (1/ε_k− − 1/ε_k+) D_m,z D_n,z / ε0²)], \
     Ẽ = (−Ex, Ey, Ez), v_k the velocity of interface k; C_mn = K_mn / (β_n − β_m); \
     row m the receiving mode, column n the differentiated mode";
pub const PROJECTION_DEFINITION: &str = "G c = b with G_ij = (1/4) ∫ (E_j × H_i* + E_i* × H_j) · x dz \
     and b_i = (1/4) ∫ (E × H_i* + E_i* × H) · x dz over the support, E and H the supplied field";

/// A complex number as `[real, imaginary]`.
pub type C2 = [f64; 2];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Conventions {
    pub length: String,
    pub wavenumber: String,
    pub electric_field: String,
    pub magnetic_field: String,
    pub power: String,
    pub stack_normal: String,
    pub propagation_axis: String,
    pub invariant_axis: String,
    pub origin: String,
    pub time_convention: String,
    pub tensor_frame: String,
    pub polarisation: String,
    pub normalisation: String,
    pub interface_samples: String,
}

impl Conventions {
    pub fn current() -> Self {
        let s = |v: &str| v.to_owned();
        Self {
            length: s("m"),
            wavenumber: s("rad/m"),
            electric_field: s("V/m"),
            magnetic_field: s("A/m"),
            power: s("W per m of invariant width"),
            stack_normal: s("z"),
            propagation_axis: s("x"),
            invariant_axis: s("y"),
            origin: s("z = 0 at the first interface; layers run towards +z"),
            time_convention: s("exp(+i*beta*x - i*omega*t)"),
            tensor_frame: s(
                "relative permittivity and permeability tensors are expressed in the \
                 (x, y, z) frame above; a region's rotation R maps its material frame to that frame: \
                 T = R T_material R^T",
            ),
            polarisation: s(
                "a property of each mode: TE has Ey, Hx, Hz and TM has Hy, Ex, Ez when \
                 every region leaves y decoupled; otherwise modes are hybrid, with all six components",
            ),
            normalisation: s(
                "unit signed longitudinal power per m of invariant width; Ey + Z0*Hy at \
                 the left interface real and positive, or Ex + Z0*Hx when that vanishes (named in each \
                 profile)",
            ),
            interface_samples: s("a sample on an interface takes the limit from +z"),
        }
    }
}

/// A scalar dispersion model: one relative permittivity and permeability.
/// Internally tagged by `"kind"`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScalarModel {
    Constant {
        relative_permittivity: f64,
        relative_permeability: f64,
    },
    /// ε(λ) = constant + Σ Bⱼ λ² / (λ² − λⱼ²), with a constant permeability.
    Sellmeier {
        sellmeier: Sellmeier,
        relative_permeability: f64,
    },
    /// ε(k0) = ε∞ + Σ Δεⱼ Ωⱼ² / (Ωⱼ² − k0² − i Γⱼ k0), angular wavenumbers
    /// k0 = ω/c in rad/m.
    Lorentz {
        epsilon_infinity: f64,
        oscillators: Vec<Oscillator>,
        relative_permeability: f64,
    },
    /// ε(k0) = ε∞ − Ωp² / (k0² + i Γ k0) + Σ Δεⱼ Ωⱼ² / (Ωⱼ² − k0² − i Γⱼ k0).
    DrudeLorentz {
        epsilon_infinity: f64,
        plasma_rad_per_m: f64,
        damping_rad_per_m: f64,
        oscillators: Vec<Oscillator>,
        relative_permeability: f64,
    },
    /// A complex permittivity tabulated at ascending wavelengths, linearly
    /// interpolated in k0 and held constant at its value at the operating
    /// wavelength, which must lie inside the table.
    Tabulated {
        wavelength_m: Vec<f64>,
        relative_permittivity: Vec<C2>,
        relative_permeability: f64,
    },
}

/// One Lorentz oscillator: its static contribution Δε, resonance Ω and
/// damping Γ as angular wavenumbers.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Oscillator {
    pub delta_epsilon: f64,
    pub resonance_rad_per_m: f64,
    pub damping_rad_per_m: f64,
}

/// A stack axis (x, y, z) or a material's principal axis (a, b, c).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    X,
    Y,
    Z,
    A,
    B,
    C,
}

impl Axis {
    pub fn name(self) -> &'static str {
        ["x", "y", "z", "a", "b", "c"][self as usize]
    }
}

/// A tensor material in its own frame. Internally tagged by `"kind"`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum TensorMaterial {
    /// One scalar model on each principal axis.
    Principal {
        a: ScalarModel,
        b: ScalarModel,
        c: ScalarModel,
    },
    /// Constant complex tensors, rows first.
    Tensor {
        relative_permittivity: [[C2; 3]; 3],
        relative_permeability: [[C2; 3]; 3],
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Sellmeier {
    pub constant: f64,
    pub terms: Vec<SellmeierTerm>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SellmeierTerm {
    pub coefficient: f64,
    pub pole_wavelength_m: f64,
}

/// A layer or exterior material. Internally tagged by `"kind"`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Material {
    /// One scalar model for every direction.
    Isotropic { model: ScalarModel },
    /// One scalar model on each stack axis.
    Diagonal {
        x: ScalarModel,
        y: ScalarModel,
        z: ScalarModel,
    },
    /// A tensor material and the rotation, rows first, from its frame to the
    /// stack frame: column k holds the stack-frame components of axis k.
    Full {
        material: TensorMaterial,
        rotation: [[f64; 3]; 3],
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub material: Material,
    pub thickness_m: f64,
}

/// How one side of the stack ends. Internally tagged by `"kind"`; an open
/// side is omitted from the record, and an explicit `{"kind": "open"}` reads
/// as the same open side, so open stacks keep their form and hash
/// (docs/decisions/0009).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Termination {
    #[default]
    Open,
    /// A perfect electric or magnetic wall at absolute z in the stack frame.
    Wall {
        #[serde(rename = "type")]
        kind: WallType,
        z_m: f64,
    },
    /// A wall-backed perfectly matched layer starting at absolute z in the
    /// stack frame and extending outward by its thickness.
    Pml {
        start_z_m: f64,
        thickness_m: f64,
        profile: StretchProfile,
        backing: WallType,
    },
}

/// The complex stretch of a PML, s(ζ) = 1 + c (ζ/d)^m. Internally tagged by
/// `"kind"`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StretchProfile {
    Polynomial { order: f64, strength: C2 },
}

impl Termination {
    pub fn is_open(&self) -> bool {
        *self == Self::Open
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WallType {
    Pec,
    Pmc,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stack {
    pub left: Material,
    pub layers: Vec<Layer>,
    pub right: Material,
    #[serde(default, skip_serializing_if = "Termination::is_open")]
    pub left_termination: Termination,
    #[serde(default, skip_serializing_if = "Termination::is_open")]
    pub right_termination: Termination,
}

/// The modes a request asks for: TE or TM of a separable stack, or every
/// mode. Resolved to `all` when omitted.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Family {
    #[serde(rename = "TE")]
    Te,
    #[serde(rename = "TM")]
    Tm,
    #[default]
    #[serde(rename = "all")]
    All,
}

/// The field family of one mode.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label {
    #[serde(rename = "TE")]
    Te,
    #[serde(rename = "TM")]
    Tm,
    #[serde(rename = "hybrid")]
    Hybrid,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Forward,
    Backward,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Refinement {
    /// Absolute residual limit, in the characteristic's gauge.
    pub residual_atol: f64,
    /// Residual limit relative to k0. The characteristic is linear in
    /// wavenumber, so this limit means the same at every device scale.
    pub residual_rtol: f64,
    pub native_atol: f64,
    pub native_rtol: f64,
    pub max_updates: usize,
    pub max_backtracks: usize,
    pub max_evaluations: usize,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GuidedRequest {
    pub wavelength_m: f64,
    #[serde(default)]
    pub family: Family,
    pub direction: Direction,
    /// Open interval of |beta|.
    pub abs_beta_rad_per_m: [f64; 2],
    pub cutoff_margin_rad_per_m: f64,
    /// In cycles of pi, as in lamina-mode.
    pub phase_tolerance: f64,
    pub max_subdivisions: usize,
    pub refinement: Refinement,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GuidedInput {
    pub schema: String,
    pub schema_version: u32,
    pub stack: Stack,
    pub request: GuidedRequest,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Completeness {
    /// One accepted root per counted state in the eligible window.
    Complete,
    /// A count exists but some states are unresolved.
    Partial,
    /// An endpoint phase was undecidable, so no count exists.
    CountUnknown,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Mode {
    pub index: usize,
    pub beta_rad_per_m: C2,
    pub n_eff: C2,
    pub label: Label,
    /// Shared by the modes whose |β| lie within the basis's degeneracy gap
    /// of a neighbour; null for a mode alone.
    pub degenerate_group: Option<usize>,
    pub native_coordinate: C2,
    pub characteristic_value: C2,
    pub characteristic_derivative: C2,
    /// |characteristic_value| at the accepted root.
    pub residual: f64,
    /// The limit the residual was judged against: the configured one, or the
    /// characteristic's round-off floor at the root where that is larger.
    pub residual_limit: f64,
    pub correction: Option<f64>,
    pub correction_limit: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Gap {
    pub abs_beta_rad_per_m: [f64; 2],
    pub expected: Option<usize>,
    pub cause: String,
    pub detail: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GuidedBasis {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input: GuidedInput,
    pub input_hash: String,
    pub k0_rad_per_m: f64,
    pub light_line_rad_per_m: f64,
    pub upper_bound_rad_per_m: f64,
    pub eligible_rad_per_m: Option<[f64; 2]>,
    pub expected: Option<usize>,
    pub found: usize,
    pub completeness: Completeness,
    /// "oscillation" (TE or TM of isotropic and diagonal regions) or
    /// "argument_principle".
    pub count_method: String,
    /// Null for an oscillation count.
    pub count_evidence: Option<CountEvidence>,
    /// Modes whose |β| differ by no more than this share a degenerate group.
    pub degeneracy_gap_rad_per_m: f64,
    /// Left exterior, layers, right exterior, as solved.
    pub regions: Vec<SolvedRegion>,
    pub modes: Vec<Mode>,
    pub unresolved: Vec<Gap>,
}

/// A region as solved: its class and separability, derived from its model
/// and rotation, and its stack-frame tensors at the operating wavelength.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SolvedRegion {
    /// "isotropic", "diagonal" or "full".
    pub class: String,
    pub separable: bool,
    /// Rows first.
    pub relative_permittivity: [[C2; 3]; 3],
    pub relative_permeability: [[C2; 3]; 3],
}

/// Evidence of an argument-principle count.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CountEvidence {
    /// "TE", "TM" or "coupled".
    pub channel: String,
    /// The counted β rectangles, left to right in |β|.
    pub rectangles_rad_per_m: Vec<Rect2>,
    /// Per rectangle, the backend whose characteristic was counted.
    pub count_backends: Vec<String>,
    /// The sampled conditions of the counting regions; null when refused.
    pub region: Option<CountRegion>,
    /// How far each end of the interval moved inside to clear a root on it.
    pub endpoint_shift_rad_per_m: [f64; 2],
    /// Per mode, the norm of the field outside its label's family relative
    /// to the whole, at the left interface; one for a hybrid mode.
    pub off_family: Vec<f64>,
    /// On a separable stack counted on the coupled channel, the TE and TM
    /// counts of the same interval.
    pub separable_counts: Option<[Option<usize>; 2]>,
}

/// The least margins over the sampled counting regions.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CountRegion {
    pub half_height_rad_per_m: f64,
    /// Least distance between an outgoing and an incoming exterior root,
    /// relative to the roots' scale.
    pub exterior_separation: f64,
    /// Least |Im n| of an exterior root relative to the roots' scale.
    pub pair_margin: f64,
    /// Least σ_min/σ_max of the exterior reference rows of the incoming waves.
    pub gauge_conditioning: f64,
    pub samples: usize,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PowerNormalisation {
    pub signed_power_w_per_m: f64,
    /// Common multiplier applied to the backend seed fields.
    pub scale: C2,
    /// The phase reference of the seed at the left interface.
    pub phase_reference: C2,
    /// "Ey+Z0Hy", or "Ex+Z0Hx" where that vanishes.
    pub phase_reference_component: String,
    /// (1/2) ∫ (E × H) · x dz of the scaled fields, unconjugated; null for TE
    /// and TM modes of isotropic and diagonal regions.
    pub bilinear_norm_w_per_m: Option<C2>,
    pub seed_power_w_per_m: f64,
    /// Null for modes solved on the coupled channel.
    pub seed_exterior_power_w_per_m: Option<[f64; 2]>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GuidedProfile {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub input_hash: String,
    pub mode_index: usize,
    pub beta_rad_per_m: C2,
    pub z_m: Vec<f64>,
    /// Per sample, the (x, y, z) components.
    pub electric_real: Vec<[f64; 3]>,
    pub electric_imag: Vec<[f64; 3]>,
    pub magnetic_real: Vec<[f64; 3]>,
    pub magnetic_imag: Vec<[f64; 3]>,
    pub normalisation: PowerNormalisation,
    /// Null for modes solved on the coupled channel.
    pub relative_boundary_defect: Option<f64>,
    /// "-z" when samples on an interface took the limit from -z; omitted
    /// for the default +z, so other profiles keep their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_side: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Partial {
    /// "k0", "beta" or "thickness".
    pub parameter: String,
    pub layer: Option<usize>,
    pub value: Option<C2>,
    pub unit: String,
    pub held_fixed: Option<String>,
    pub failure: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Slope {
    /// "dbeta_dk0" or "dbeta_dthickness".
    pub name: String,
    pub layer: Option<usize>,
    pub value: Option<C2>,
    pub unit: String,
    pub failure: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LocalDerivatives {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input_hash: String,
    pub mode_index: usize,
    pub characteristic: Option<C2>,
    pub characteristic_failure: Option<String>,
    pub partials: Vec<Partial>,
    pub slopes: Vec<Slope>,
}

/// A parameter of the stack or its materials. Region indices run left
/// exterior (0), layers (1..=n), right exterior (n + 1); interface indices run
/// 0..=n from the left. See docs/decisions/0006 for units.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Parameter {
    Thickness {
        layer: usize,
    },
    Interface {
        interface: usize,
    },
    Translation,
    Wavelength,
    /// The stack-frame entry `[row, column]` of ε, or with no component the
    /// identity: every diagonal entry at once.
    Permittivity {
        region: usize,
        component: Option<[usize; 2]>,
    },
    Permeability {
        region: usize,
        component: Option<[usize; 2]>,
    },
    /// A turn of the region's material about a stack axis, per radian:
    /// dT/dθ = G T − T G with G v = axis × v.
    Rotation {
        region: usize,
        axis: Axis,
    },
    /// A parameter of the scalar model on `axis` (x, y, z of a diagonal
    /// region, a, b, c of a principal one; null for an isotropic region).
    SellmeierConstant {
        region: usize,
        axis: Option<Axis>,
    },
    SellmeierCoefficient {
        region: usize,
        axis: Option<Axis>,
        term: usize,
    },
    SellmeierPoleWavelength {
        region: usize,
        axis: Option<Axis>,
        term: usize,
    },
}

/// Conditioning of a simple root's implicit derivative.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Conditioning {
    pub characteristic: C2,
    pub characteristic_direction: C2,
    pub characteristic_beta: C2,
    /// Null where the backend states no threshold.
    pub denominator_threshold: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
    MaterialAttached,
    FixedLab,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GuidedSensitivity {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input_hash: String,
    pub mode_index: usize,
    pub parameter: Parameter,
    pub parameter_unit: String,
    pub frame: Frame,
    pub beta_rad_per_m: C2,
    /// dβ/dp in rad/m per parameter unit.
    pub dbeta_rad_per_m: C2,
    pub conditioning: Conditioning,
    pub z_m: Vec<f64>,
    pub electric_real: Vec<[f64; 3]>,
    pub electric_imag: Vec<[f64; 3]>,
    pub magnetic_real: Vec<[f64; 3]>,
    pub magnetic_imag: Vec<[f64; 3]>,
    /// Derivatives per parameter unit; zero where `sample_failures` names a cause.
    pub d_electric_real: Vec<[f64; 3]>,
    pub d_electric_imag: Vec<[f64; 3]>,
    pub d_magnetic_real: Vec<[f64; 3]>,
    pub d_magnetic_imag: Vec<[f64; 3]>,
    pub sample_failures: Vec<Option<String>>,
    /// Left exterior, layers, right exterior; null for modes solved on the
    /// coupled channel.
    pub power_fractions: Option<Vec<f64>>,
    pub power_fraction_rates: Option<Vec<f64>>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct GroupIndex {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input_hash: String,
    pub mode_index: usize,
    pub value: f64,
    pub derivative: C2,
    pub energy_estimate: f64,
    pub relative_discrepancy: f64,
    pub tolerance: f64,
    pub conditioning: Conditioning,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PowerOverlap {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub definition: String,
    pub first_input_hash: String,
    pub first_mode_index: usize,
    pub second_input_hash: String,
    pub second_mode_index: usize,
    /// Each basis's first interface in a common frame.
    pub origins_m: [f64; 2],
    pub power_w_per_m: C2,
    /// Analytic tails beyond the outermost interfaces: left, right.
    pub exterior_power_w_per_m: [C2; 2],
    pub partition_m: Vec<f64>,
    pub sample_count: usize,
    pub quadrature_change_w_per_m: f64,
}

/// A quadratic form of two modes' fields `(E, Z0 H)` (see `FieldForm`).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(tag = "form", rename_all = "snake_case", deny_unknown_fields)]
pub enum FieldFormSpec {
    /// (1/2) ∫ (E_b × H_a*) · x dz, W/m.
    PowerFlux,
    /// (1/2) ∫ (E_a × H_b) · x dz, W/m, unconjugated.
    Cross,
    /// (1/4) ε0 ∫ E_a* · ε E_b dz, J/m².
    ElectricEnergy,
    /// (1/4) μ0 ∫ H_a* · μ H_b dz, J/m².
    MagneticEnergy,
    /// ∫ f_a W f_b dz on f = (E, Z0 H), V²/m; f_a conjugated when `conjugate`.
    Custom {
        weight: Vec<Vec<C2>>,
        conjugate: bool,
    },
}

/// Closed-form region integrals of two unit-power modes of one basis.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FieldIntegrals {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input_hash: String,
    pub first_mode_index: usize,
    pub second_mode_index: usize,
    pub forms: Vec<FieldFormSpec>,
    /// `values[form][region]`: left exterior, layers left to right, right exterior.
    pub values: Vec<Vec<C2>>,
    /// Interface positions, the first interface at 0.
    pub boundaries_m: Vec<f64>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct OverlapSensitivity {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub definition: String,
    pub first_input_hash: String,
    pub first_mode_index: usize,
    pub second_input_hash: String,
    pub second_mode_index: usize,
    /// None holds that stack fixed.
    pub first_parameter: Option<Parameter>,
    pub second_parameter: Option<Parameter>,
    pub parameter_unit: String,
    pub origins_m: [f64; 2],
    pub power_w_per_m: C2,
    pub exterior_power_w_per_m: [C2; 2],
    pub partition_m: Vec<f64>,
    pub sample_count: usize,
    pub quadrature_change_w_per_m: f64,
    /// W/m per parameter unit; None where `derivative_failure` names a cause.
    pub power_rate_w_per_m: Option<C2>,
    pub exterior_rates_w_per_m: Option<[C2; 2]>,
    pub rate_sample_count: Option<usize>,
    pub rate_quadrature_change_w_per_m: Option<f64>,
    pub derivative_failure: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Reciprocity {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub definition: String,
    pub first_input_hash: String,
    pub first_mode_index: usize,
    pub second_input_hash: String,
    pub second_mode_index: usize,
    pub origins_m: [f64; 2],
    pub flux_w_per_m: C2,
    pub exterior_flux_w_per_m: [C2; 2],
    pub partition_m: Vec<f64>,
    pub sample_count: usize,
    pub quadrature_change_w_per_m: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct LocalCoupling {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub definition: String,
    pub input_hash: String,
    pub parameter: Parameter,
    pub parameter_unit: String,
    /// Modes whose |β| differ by no more than this share a group.
    pub gap_rad_per_m: f64,
    /// Rows first, in rad/m per parameter unit.
    pub perturbation_matrix_real: Vec<Vec<f64>>,
    pub perturbation_matrix_imag: Vec<Vec<f64>>,
    /// Rows first, per parameter unit; null on the diagonal and within a group.
    pub coefficients_real: Vec<Vec<Option<f64>>>,
    pub coefficients_imag: Vec<Vec<Option<f64>>>,
    pub unresolved_groups: Vec<Vec<usize>>,
    pub quadrature_change_rad_per_m: f64,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FieldProjection {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub definition: String,
    pub input_hash: String,
    /// Caller-supplied identity of the field; null when unidentified.
    pub field_id: Option<String>,
    /// In the supplied field's coordinate.
    pub support_m: [f64; 2],
    pub interfaces_m: Vec<f64>,
    /// The basis's first interface in the supplied field's coordinate.
    pub origin_m: f64,
    pub rank_rtol: f64,
    pub gram_real: Vec<Vec<f64>>,
    pub gram_imag: Vec<Vec<f64>>,
    pub right_hand_side_real: Vec<f64>,
    pub right_hand_side_imag: Vec<f64>,
    pub rank: usize,
    pub singular_values_w_per_m: Vec<f64>,
    /// Distinct samples of the supplied field.
    pub field_sample_count: usize,
    pub quadrature_change_w_per_m: f64,
    /// Present at full numerical rank only.
    pub coefficients_real: Option<Vec<f64>>,
    pub coefficients_imag: Option<Vec<f64>>,
    pub condition_number: Option<f64>,
    pub residual_w_per_m: Option<f64>,
    /// The reconstruction of tabulated data ("linear", "quadratic" or
    /// "cell_average"); omitted for a supplied callable, so its records keep
    /// their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruction: Option<String>,
}

/// The definitions every modal basis, profile and basis pairing carries.
/// Parsing rejects any other text (docs/decisions/0011).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Definitions {
    pub unconjugated_pairing: String,
    pub conjugated_pairing: String,
    pub normalisation: String,
    pub sign_rule: String,
    pub ordering: String,
    pub degenerate_basis: String,
}

impl Definitions {
    pub fn current() -> Self {
        let s = |v: &str| v.to_owned();
        Self {
            unconjugated_pairing: s("(1/4) ∫ (E1 × H2 + E2 × H1) · x dz̃; dz̃ = s dz in a PML; \
                 open tails by analytic continuation"),
            conjugated_pairing: s("(1/4) ∫ (E1 × H2* + E2* × H1) · x dz, real coordinate, \
                 PML equivalent-medium fields"),
            normalisation: s("unit unconjugated self-pairing, 1 W/m"),
            sign_rule: s(
                "Re(Ey + Z0 Hy) > 0 at the first interface; at a wall on it \
                 Re(Ey + Z0 Hy + i(Z0 Hx − Ex)) > 0; ties by Im",
            ),
            ordering: s("decreasing Re β², then decreasing Im β², then decreasing Re β"),
            degenerate_basis: s(
                "unconjugated Löwdin within groups, principal G^(-1/2), then the sign rule",
            ),
        }
    }
}

/// A window of the complex β plane. Internally tagged by `"kind"`.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Window {
    /// A β rectangle on the direct chart: ascending real and imaginary bounds.
    Wavenumber {
        re_rad_per_m: [f64; 2],
        im_rad_per_m: [f64; 2],
    },
    /// A rectangle in the dimensionless conformal coordinate z of a stack
    /// with an open side, less than one period, 2π, tall.
    Chart { re: [f64; 2], im: [f64; 2] },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModalBasisInput {
    pub schema: String,
    pub schema_version: u32,
    pub stack: Stack,
    pub wavelength_m: f64,
    /// TE or TM: a modal basis spans one polarisation.
    pub family: Family,
    pub window: Window,
    /// Resolved on validation: 1e-6 k0 when not given.
    pub degeneracy_gap_rad_per_m: Option<f64>,
    pub self_pairing_rtol: f64,
    /// Explicit finite-distance fields; never certifies leakage accuracy.
    #[serde(default, skip_serializing_if = "is_false")]
    pub finite_distance_fields: bool,
    /// Optional absolute fresh-field characteristic limit in the backend gauge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_characteristic_limit: Option<f64>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BasisStatus {
    Complete,
    Incomplete,
    CountFailed,
}

/// A rectangle as `[[re_low, re_high], [im_low, im_high]]`.
pub type Rect2 = [[f64; 2]; 2];

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct UnresolvedRegion {
    /// In the chart's coordinate: rad/m on the wavenumber chart,
    /// dimensionless z on a conformal chart.
    pub bounds: Rect2,
    pub beta_image_rad_per_m: Rect2,
    pub count: Option<usize>,
    pub cause: String,
    pub detail: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BasisMode {
    pub index: usize,
    pub beta_rad_per_m: C2,
    pub n_eff: C2,
    pub mode_type: String,
    pub direction: Direction,
    /// Per side: the sheet of an open side, null for a closed one.
    pub sheet: [Option<String>; 2],
    /// |characteristic| at the accepted root.
    pub residual: f64,
    pub self_pairing_raw_w_per_m: C2,
    /// "unit" or "ill_conditioned".
    pub normalisation: String,
    /// |⟨u, u⟩| over the bounded-region field scale.
    pub self_pairing_ratio: f64,
    /// "first_interface" or "wall_on_first_interface".
    pub sign_reference: String,
    pub sign_margin: Option<f64>,
    pub sign_ambiguous: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_qualification: Option<FiniteFieldEvidence>,
    /// Actual search backend, retained for the coupled workflow.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_backend: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModalBasis {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub definitions: Definitions,
    pub assumption: String,
    pub input: ModalBasisInput,
    pub input_hash: String,
    pub k0_rad_per_m: f64,
    pub chart: String,
    pub window_beta_image_rad_per_m: Rect2,
    pub scope: String,
    pub status: BasisStatus,
    pub expected: Option<usize>,
    pub found: usize,
    pub unresolved: Vec<UnresolvedRegion>,
    /// Near-degenerate groups of two or more modes.
    pub groups: Vec<Vec<usize>>,
    pub modes: Vec<BasisMode>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ModalProfile {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub definitions: Definitions,
    pub input_hash: String,
    pub mode_index: usize,
    pub beta_rad_per_m: C2,
    pub z_m: Vec<f64>,
    /// Per sample: "layer", "gap", "pml" or "exterior".
    pub region: Vec<String>,
    pub electric_real: Vec<[f64; 3]>,
    pub electric_imag: Vec<[f64; 3]>,
    pub magnetic_real: Vec<[f64; 3]>,
    pub magnetic_imag: Vec<[f64; 3]>,
    /// For a stack with a PML side, per sample the stretched coordinate z̃
    /// and the stretch s, `null` outside a PML, and what the fields are
    /// there; omitted otherwise, so other profiles keep their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pml: Option<PmlSamples>,
    /// "-z" when samples on an interface took the limit from -z; omitted
    /// for the default +z.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_side: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_qualification: Option<FiniteFieldEvidence>,
}

/// The fixed statement of what a profile's fields are inside a PML.
pub const PML_FIELDS: &str = "continued fields at the stretched coordinate z̃; \
     the equivalent-medium fields in real z have the same tangential components and \
     normal components s Ez and s Hz";

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PmlSamples {
    pub fields: String,
    pub stretched_z_m: Vec<Option<C2>>,
    pub stretch: Vec<Option<C2>>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BasisPairing {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub definitions: Definitions,
    pub first_input_hash: String,
    pub second_input_hash: String,
    pub origins_m: [f64; 2],
    /// Mode indices of the rows (first basis) and columns (second basis).
    pub rows: Vec<usize>,
    pub columns: Vec<usize>,
    /// Rows first, in W/m.
    pub unconjugated_real: Vec<Vec<f64>>,
    pub unconjugated_imag: Vec<Vec<f64>>,
    /// Rows first, in W/m; null where the entry is absent, with its cause.
    pub conjugated_real: Vec<Vec<Option<f64>>>,
    pub conjugated_imag: Vec<Vec<Option<f64>>>,
    pub conjugated_absent: Vec<Vec<Option<String>>>,
    pub singular_values_w_per_m: Vec<f64>,
    pub leading_condition_numbers: Vec<f64>,
    pub self_defects: [f64; 2],
    pub sample_count: usize,
    pub quadrature_change_w_per_m: f64,
    pub status: [BasisStatus; 2],
    pub scope: [String; 2],
}

/// One exterior wave of a supplied field beyond its support: the edge
/// fields times exp(iκζ) at outward distance ζ.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ExteriorWave {
    pub kappa_rad_per_m: C2,
    pub electric_real: [f64; 3],
    pub electric_imag: [f64; 3],
    pub magnetic_real: [f64; 3],
    pub magnetic_imag: [f64; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BasisProjection {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub definitions: Definitions,
    pub definition: String,
    pub assumption: String,
    pub input_hash: String,
    /// Caller-supplied identity of the field; null when unidentified.
    pub field_id: Option<String>,
    /// In the supplied field's coordinate.
    pub support_m: [f64; 2],
    pub interfaces_m: Vec<f64>,
    /// The basis's first interface in the supplied field's coordinate.
    pub origin_m: f64,
    /// Left and right continuations beyond the support.
    pub exterior: [Vec<ExteriorWave>; 2],
    pub rank_rtol: f64,
    /// Basis indices of the rows and columns.
    pub modes: Vec<usize>,
    pub gram_real: Vec<Vec<f64>>,
    pub gram_imag: Vec<Vec<f64>>,
    pub right_hand_side_real: Vec<f64>,
    pub right_hand_side_imag: Vec<f64>,
    pub rank: usize,
    pub singular_values_w_per_m: Vec<f64>,
    /// max |G − I|.
    pub gram_defect: f64,
    pub partition_m: Vec<f64>,
    /// Distinct samples of the supplied field.
    pub field_sample_count: usize,
    pub sample_count: usize,
    pub quadrature_change_w_per_m: f64,
    /// Present at full numerical rank only.
    pub coefficients_real: Option<Vec<f64>>,
    pub coefficients_imag: Option<Vec<f64>>,
    pub condition_number: Option<f64>,
    pub equation_residual_w_per_m: Option<f64>,
    pub field_scale_w_per_m: f64,
    pub residual_scale_w_per_m: Option<f64>,
    /// Null below full rank or for a zero field.
    pub relative_residual: Option<f64>,
    /// True for a basis without the radiation continuum: the residual then
    /// includes the field's radiation content.
    pub residual_includes_continuum: bool,
    pub status: BasisStatus,
    pub scope: String,
    /// The reconstruction of tabulated data ("linear", "quadratic" or
    /// "cell_average"); omitted for a supplied callable, so its records keep
    /// their form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reconstruction: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BasisLocalCoupling {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub definitions: Definitions,
    pub definition: String,
    pub assumption: String,
    pub input_hash: String,
    pub parameter: Parameter,
    pub parameter_unit: String,
    /// Modes whose β differ by no more than this share a group.
    pub gap_rad_per_m: f64,
    /// Basis indices of the rows and columns.
    pub modes: Vec<usize>,
    /// Rows first, in rad/m per parameter unit.
    pub perturbation_matrix_real: Vec<Vec<f64>>,
    pub perturbation_matrix_imag: Vec<Vec<f64>>,
    /// Rows first, per parameter unit; null on the diagonal and within a group.
    pub coefficients_real: Vec<Vec<Option<f64>>>,
    pub coefficients_imag: Vec<Vec<Option<f64>>>,
    /// Groups of two or more, as basis indices.
    pub groups: Vec<Vec<usize>>,
    pub partition_m: Vec<f64>,
    pub sample_count: usize,
    pub quadrature_change_rad_per_m: f64,
    pub status: BasisStatus,
    pub scope: String,
}

/// Records with a schema identity that can be checked after deserialisation.
pub trait Record: Serialize + for<'de> Deserialize<'de> {
    const SCHEMA: &'static str;
    const VERSION: u32 = SCHEMA_VERSION;
    fn identity(&self) -> (&str, u32);
    /// Conventions, where the record carries them.
    fn conventions(&self) -> Option<&Conventions> {
        None
    }
    /// Further checks beyond schema and conventions.
    fn check(&self) -> Result<(), String> {
        Ok(())
    }
}

macro_rules! record {
    ($ty:ty, $schema:expr, conventions) => {
        impl Record for $ty {
            const SCHEMA: &'static str = $schema;
            fn identity(&self) -> (&str, u32) {
                (&self.schema, self.schema_version)
            }
            fn conventions(&self) -> Option<&Conventions> {
                Some(&self.conventions)
            }
        }
    };
}

impl Record for GuidedInput {
    const SCHEMA: &'static str = INPUT_SCHEMA;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
}

impl Record for GuidedBasis {
    const SCHEMA: &'static str = BASIS_SCHEMA;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
    fn conventions(&self) -> Option<&Conventions> {
        Some(&self.conventions)
    }
    fn check(&self) -> Result<(), String> {
        check_identity(&self.input)?;
        if self.input_hash != digest(&self.input)? {
            return Err("input_hash does not match the input".into());
        }
        if self.found != self.modes.len() {
            return Err("found does not match the number of modes".into());
        }
        Ok(())
    }
}

record!(GuidedProfile, PROFILE_SCHEMA, conventions);
record!(LocalDerivatives, DERIVATIVES_SCHEMA, conventions);
record!(GuidedSensitivity, SENSITIVITY_SCHEMA, conventions);
record!(GroupIndex, GROUP_INDEX_SCHEMA, conventions);
record!(FieldIntegrals, FIELD_INTEGRALS_SCHEMA, conventions);

macro_rules! pairing_record {
    ($ty:ty, $schema:expr, $definition:expr) => {
        impl Record for $ty {
            const SCHEMA: &'static str = $schema;
            fn identity(&self) -> (&str, u32) {
                (&self.schema, self.schema_version)
            }
            fn conventions(&self) -> Option<&Conventions> {
                Some(&self.conventions)
            }
            fn check(&self) -> Result<(), String> {
                if self.definition != $definition {
                    return Err(format!("definition differs from {}'s", $schema));
                }
                Ok(())
            }
        }
    };
}

pairing_record!(PowerOverlap, POWER_OVERLAP_SCHEMA, POWER_OVERLAP_DEFINITION);
pairing_record!(
    OverlapSensitivity,
    OVERLAP_SENSITIVITY_SCHEMA,
    OVERLAP_SENSITIVITY_DEFINITION
);
pairing_record!(Reciprocity, RECIPROCITY_SCHEMA, RECIPROCITY_DEFINITION);
pairing_record!(
    LocalCoupling,
    LOCAL_COUPLING_SCHEMA,
    LOCAL_COUPLING_DEFINITION
);
pairing_record!(FieldProjection, PROJECTION_SCHEMA, PROJECTION_DEFINITION);

impl Record for ModalBasisInput {
    const SCHEMA: &'static str = MODAL_BASIS_INPUT_SCHEMA;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
}

fn check_definitions(definitions: &Definitions, schema: &str) -> Result<(), String> {
    if *definitions != Definitions::current() {
        return Err(format!("definitions differ from {schema}'s"));
    }
    Ok(())
}

impl Record for ModalBasis {
    const SCHEMA: &'static str = MODAL_BASIS_SCHEMA;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
    fn conventions(&self) -> Option<&Conventions> {
        Some(&self.conventions)
    }
    fn check(&self) -> Result<(), String> {
        check_definitions(&self.definitions, Self::SCHEMA)?;
        check_identity(&self.input)?;
        if self.input_hash != digest(&self.input)? {
            return Err("input_hash does not match the input".into());
        }
        if self.found != self.modes.len() {
            return Err("found does not match the number of modes".into());
        }
        Ok(())
    }
}

macro_rules! defined_record {
    ($ty:ty, $schema:expr) => {
        impl Record for $ty {
            const SCHEMA: &'static str = $schema;
            fn identity(&self) -> (&str, u32) {
                (&self.schema, self.schema_version)
            }
            fn conventions(&self) -> Option<&Conventions> {
                Some(&self.conventions)
            }
            fn check(&self) -> Result<(), String> {
                check_definitions(&self.definitions, Self::SCHEMA)
            }
        }
    };
}

impl Record for ModalProfile {
    const SCHEMA: &'static str = MODAL_PROFILE_SCHEMA;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
    fn conventions(&self) -> Option<&Conventions> {
        Some(&self.conventions)
    }
    fn check(&self) -> Result<(), String> {
        check_definitions(&self.definitions, Self::SCHEMA)?;
        if let Some(pml) = &self.pml {
            if pml.fields != PML_FIELDS {
                return Err(format!("pml fields differ from {}'s", Self::SCHEMA));
            }
            let n = self.z_m.len();
            if pml.stretched_z_m.len() != n || pml.stretch.len() != n {
                return Err("pml samples do not match z_m".into());
            }
        }
        Ok(())
    }
}
defined_record!(BasisPairing, BASIS_PAIRING_SCHEMA);

macro_rules! defined_pairing_record {
    ($ty:ty, $schema:expr, $definition:expr) => {
        impl Record for $ty {
            const SCHEMA: &'static str = $schema;
            fn identity(&self) -> (&str, u32) {
                (&self.schema, self.schema_version)
            }
            fn conventions(&self) -> Option<&Conventions> {
                Some(&self.conventions)
            }
            fn check(&self) -> Result<(), String> {
                check_definitions(&self.definitions, Self::SCHEMA)?;
                if self.definition != $definition {
                    return Err(format!("definition differs from {}'s", $schema));
                }
                Ok(())
            }
        }
    };
}

defined_pairing_record!(
    BasisProjection,
    BASIS_PROJECTION_SCHEMA,
    BASIS_PROJECTION_DEFINITION
);
defined_pairing_record!(
    BasisLocalCoupling,
    BASIS_LOCAL_COUPLING_SCHEMA,
    BASIS_LOCAL_COUPLING_DEFINITION
);

pub fn check_identity<R: Record>(record: &R) -> Result<(), String> {
    let (schema, version) = record.identity();
    if schema != R::SCHEMA {
        return Err(format!("expected schema {}, found {schema}", R::SCHEMA));
    }
    if version != R::VERSION {
        return Err(format!(
            "schema version {version} is not supported (this build reads {})",
            R::VERSION
        ));
    }
    if let Some(conventions) = record.conventions()
        && *conventions != Conventions::current()
    {
        return Err("conventions differ from this schema version's".into());
    }
    record.check()
}

pub fn to_canonical<R: Record>(record: &R) -> Result<String, String> {
    serde_json::to_string(record).map_err(|e| e.to_string())
}

/// Parse, check and re-serialise, so any accepted text maps to one form.
pub fn canonicalise<R: Record>(json: &str) -> Result<(R, String), String> {
    let record: R = serde_json::from_str(json).map_err(|e| e.to_string())?;
    check_identity(&record)?;
    let canonical = to_canonical(&record)?;
    Ok((record, canonical))
}

/// SHA-256 of the canonical form, as lowercase hex.
pub fn digest<R: Record>(record: &R) -> Result<String, String> {
    let canonical = to_canonical(record)?;
    let hash = Sha256::digest(canonical.as_bytes());
    Ok(hash.iter().map(|b| format!("{b:02x}")).collect())
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Finite-distance evidence is not a relative accuracy certificate for Im(beta).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct FiniteFieldEvidence {
    pub kind: String,
    pub matching_interface: usize,
    pub relative_matching_defect: f64,
    pub strict_boundary_defect: f64,
    pub strict_characteristic: C2,
    pub reflected_boundary_defect: f64,
    pub reflected_characteristic: C2,
    pub leakage_accuracy: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AccuracyComponent {
    pub value_rad_per_m: f64,
    pub absolute_error_indicator_rad_per_m: f64,
    pub relative_error_indicator: Option<f64>,
    pub requested_tolerance_rad_per_m: f64,
    pub status: String,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BetaAccuracyEvidence {
    pub native_coordinate: C2,
    pub native_characteristic: C2,
    pub native_derivative: C2,
    pub native_residual_floor: f64,
    pub physical_characteristic: C2,
    pub physical_beta_derivative_per_rad_per_m: C2,
    pub physical_newton_correction_rad_per_m: C2,
    pub mapped_roundoff_indicator_rad_per_m: f64,
    pub indicator_is_bound: bool,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct BetaAccuracy {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub input_hash: String,
    pub mode_index: usize,
    pub source_backend: String,
    pub relative_tolerance: f64,
    pub absolute_tolerance_rad_per_m: f64,
    pub real: AccuracyComponent,
    pub imaginary: AccuracyComponent,
    pub evidence: BetaAccuracyEvidence,
}
impl Record for BetaAccuracy {
    const SCHEMA: &'static str = BETA_ACCURACY_SCHEMA;
    const VERSION: u32 = 1;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
    fn conventions(&self) -> Option<&Conventions> {
        Some(&self.conventions)
    }
    fn check(&self) -> Result<(), String> {
        if !self.relative_tolerance.is_finite()
            || self.relative_tolerance < 0.0
            || !self.absolute_tolerance_rad_per_m.is_finite()
            || self.absolute_tolerance_rad_per_m < 0.0
            || self.evidence.indicator_is_bound
        {
            return Err("invalid beta accuracy controls or bound claim".into());
        }
        let e = &self.evidence;
        for pair in [
            e.native_coordinate,
            e.native_characteristic,
            e.native_derivative,
            e.physical_characteristic,
            e.physical_beta_derivative_per_rad_per_m,
            e.physical_newton_correction_rad_per_m,
        ] {
            if !pair.into_iter().all(f64::is_finite) {
                return Err("nonfinite accuracy source evidence".into());
            }
        }
        if !e.native_residual_floor.is_finite()
            || e.native_residual_floor <= 0.0
            || !e.mapped_roundoff_indicator_rad_per_m.is_finite()
            || e.mapped_roundoff_indicator_rad_per_m <= 0.0
        {
            return Err("accuracy floor must be finite and positive".into());
        }
        let indicator = e.physical_newton_correction_rad_per_m[0]
            .hypot(e.physical_newton_correction_rad_per_m[1])
            .max(e.mapped_roundoff_indicator_rad_per_m);
        if !indicator.is_finite() {
            return Err("nonfinite accuracy indicator".into());
        }
        for c in [&self.real, &self.imaginary] {
            if ![
                c.value_rad_per_m,
                c.absolute_error_indicator_rad_per_m,
                c.requested_tolerance_rad_per_m,
            ]
            .into_iter()
            .all(f64::is_finite)
                || c.absolute_error_indicator_rad_per_m < 0.0
                || c.requested_tolerance_rad_per_m < 0.0
                || c.relative_error_indicator
                    .is_some_and(|r| !r.is_finite() || r < 0.0)
            {
                return Err("nonfinite or negative beta accuracy evidence".into());
            }
            let expected_limit = self.absolute_tolerance_rad_per_m
                + self.relative_tolerance * c.value_rad_per_m.abs();
            let close = |a: f64, b: f64| {
                a.is_finite()
                    && b.is_finite()
                    && (a - b).abs() <= 64.0 * f64::EPSILON * a.abs().max(b.abs())
            };
            if !close(c.absolute_error_indicator_rad_per_m, indicator)
                || !close(c.requested_tolerance_rad_per_m, expected_limit)
            {
                return Err("component indicator or tolerance contradicts its evidence".into());
            }
            let relative = indicator / c.value_rad_per_m.abs();
            match c.relative_error_indicator {
                Some(r) if c.value_rad_per_m != 0.0 && close(r, relative) => {}
                None if c.value_rad_per_m == 0.0 || !relative.is_finite() => {}
                _ => return Err("inconsistent relative accuracy indicator".into()),
            }
            match c.status.as_str() {
                "estimated_resolved"
                    if c.absolute_error_indicator_rad_per_m <= c.requested_tolerance_rad_per_m => {}
                "unresolved"
                    if c.absolute_error_indicator_rad_per_m >= c.requested_tolerance_rad_per_m => {}
                _ => return Err("component status contradicts its numerical indicator".into()),
            }
        }
        Ok(())
    }
}

pub const PHYSICAL_BETA_REFINEMENT_SCHEMA: &str = "lamina.physical_beta_refinement";
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhysicalBetaSource {
    pub native_units: String,
    pub native_coordinate: C2,
    pub native_characteristic: C2,
    pub native_derivative: C2,
    pub native_residual_floor: Option<f64>,
    pub native_enclosure: [f64; 4],
    pub exterior_roots_rad_per_m: [C2; 2],
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhysicalBetaRun {
    pub matching_z_m: f64,
    pub beta_rad_per_m: C2,
    pub residual_per_m: C2,
    pub beta_derivative: C2,
    pub last_correction_rad_per_m: C2,
    pub denominator_condition: f64,
    pub updates: usize,
    pub evaluations: usize,
}
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PhysicalBetaRefinement {
    pub schema: String,
    pub schema_version: u32,
    pub conventions: Conventions,
    pub assumption: String,
    pub local_assumption: String,
    pub input_hash: String,
    pub mode_index: usize,
    pub source_backend: String,
    pub source_channel: String,
    pub polarisation: String,
    pub characteristic: String,
    pub real_axis_enforced: bool,
    pub channel_evaluations: usize,
    pub indicator_is_bound: bool,
    pub original_beta_rad_per_m: C2,
    pub beta_rad_per_m: C2,
    pub k0_rad_per_m: f64,
    pub relative_tolerance: f64,
    pub absolute_tolerance_rad_per_m: f64,
    pub max_updates: usize,
    pub real: AccuracyComponent,
    pub imaginary: AccuracyComponent,
    pub source: PhysicalBetaSource,
    pub runs: [PhysicalBetaRun; 2],
}
impl Record for PhysicalBetaRefinement {
    const SCHEMA: &'static str = PHYSICAL_BETA_REFINEMENT_SCHEMA;
    const VERSION: u32 = 1;
    fn identity(&self) -> (&str, u32) {
        (&self.schema, self.schema_version)
    }
    fn conventions(&self) -> Option<&Conventions> {
        Some(&self.conventions)
    }
    fn check(&self) -> Result<(), String> {
        let bad = || "inconsistent physical beta refinement evidence".to_string();
        let close = |a: f64, b: f64| {
            a.is_finite()
                && b.is_finite()
                && (a - b).abs() <= 128.0 * f64::EPSILON * a.abs().max(b.abs())
        };
        let finite = |a: C2| a.into_iter().all(f64::is_finite);
        if self.local_assumption
            != "caller_assumed_holomorphic_in_k0_and_beta_and_regular_in_thickness"
            || self.channel_evaluations
                != if self.source_channel == "coupled" {
                    2
                } else {
                    0
                }
            || self.characteristic != "core.scalar_state_ratio"
            || self.indicator_is_bound
            || !self.k0_rad_per_m.is_finite()
            || self.k0_rad_per_m <= 0.0
            || !self.relative_tolerance.is_finite()
            || self.relative_tolerance < 0.0
            || !self.absolute_tolerance_rad_per_m.is_finite()
            || self.absolute_tolerance_rad_per_m < 0.0
            || !(2..=256).contains(&self.max_updates)
            || !["TE", "TM"].contains(&self.polarisation.as_str())
            || !["TE", "TM", "coupled"].contains(&self.source_channel.as_str())
            || !["cm^-1", "dimensionless"].contains(&self.source.native_units.as_str())
        {
            return Err(bad());
        }
        for p in [
            self.original_beta_rad_per_m,
            self.beta_rad_per_m,
            self.source.native_coordinate,
            self.source.native_characteristic,
            self.source.native_derivative,
            self.source.exterior_roots_rad_per_m[0],
            self.source.exterior_roots_rad_per_m[1],
        ] {
            if !finite(p) {
                return Err(bad());
            }
        }
        let bounds = self.source.native_enclosure;
        if !bounds.into_iter().all(f64::is_finite)
            || bounds[0] >= bounds[1]
            || bounds[2] >= bounds[3]
            || self
                .source
                .native_residual_floor
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
        {
            return Err(bad());
        }
        for r in &self.runs {
            if !r.matching_z_m.is_finite()
                || !r.denominator_condition.is_finite()
                || r.denominator_condition <= 0.0
                || r.denominator_condition > 1.0 + 128.0 * f64::EPSILON
                || r.updates > self.max_updates
                || r.evaluations != r.updates + 1
                || ![
                    r.beta_rad_per_m,
                    r.residual_per_m,
                    r.beta_derivative,
                    r.last_correction_rad_per_m,
                ]
                .into_iter()
                .all(finite)
            {
                return Err(bad());
            }
            let f = lamina_mode::Complex::new(r.residual_per_m[0], r.residual_per_m[1]);
            let d = lamina_mode::Complex::new(r.beta_derivative[0], r.beta_derivative[1]);
            if d.norm() == 0.0 {
                return Err(bad());
            }
            let correction = f / d;
            if !close(correction.re, r.last_correction_rad_per_m[0])
                || !close(correction.im, r.last_correction_rad_per_m[1])
            {
                return Err(bad());
            }
        }
        if self.runs[0].matching_z_m == self.runs[1].matching_z_m {
            return Err(bad());
        }
        if self.real_axis_enforced
            && (self.beta_rad_per_m[1] != 0.0
                || self
                    .source
                    .exterior_roots_rad_per_m
                    .iter()
                    .any(|p| p[1] <= 0.0))
        {
            return Err(bad());
        }
        let beta = self.beta_rad_per_m;
        let floor = 64.0 * f64::EPSILON * beta[0].abs().max(self.k0_rad_per_m);
        let mut indicators = [
            floor.max((self.runs[0].beta_rad_per_m[0] - self.runs[1].beta_rad_per_m[0]).abs()),
            (64.0 * f64::EPSILON * beta[1].abs())
                .max((self.runs[0].beta_rad_per_m[1] - self.runs[1].beta_rad_per_m[1]).abs()),
        ];
        for r in &self.runs {
            indicators[0] = indicators[0].max(r.last_correction_rad_per_m[0].abs());
            indicators[1] = indicators[1].max(r.last_correction_rad_per_m[1].abs()).max(
                r.beta_derivative[1].abs() / r.beta_derivative[0].hypot(r.beta_derivative[1])
                    * floor,
            );
        }
        for (j, c) in [&self.real, &self.imaginary].into_iter().enumerate() {
            let limit = self.absolute_tolerance_rad_per_m + self.relative_tolerance * beta[j].abs();
            if !close(c.value_rad_per_m, beta[j])
                || !close(beta[j], self.runs[0].beta_rad_per_m[j])
                || !close(c.absolute_error_indicator_rad_per_m, indicators[j])
                || !close(c.requested_tolerance_rad_per_m, limit)
                || c.status != "estimated_resolved"
                || c.absolute_error_indicator_rad_per_m > limit
            {
                return Err(bad());
            }
            let relative = indicators[j] / beta[j].abs();
            match c.relative_error_indicator {
                Some(v) if beta[j] != 0.0 && close(v, relative) => {}
                None if beta[j] == 0.0 || !relative.is_finite() => {}
                _ => return Err(bad()),
            }
        }
        Ok(())
    }
}
