"""Python bindings over the lamina-mode guided basis.

Enumerate the guided modes of a planar multilayer,
sample their unit-power fields, evaluate their local derivatives and pair
modes with each other and with supplied fields. For a stack closed by walls,
find every mode in a window of the complex β plane as a counted, normalised
modal basis, and pair two such bases. Every quantity is SI with its
unit in its name: lengths in metres, wavenumbers in rad/m, fields in V/m and
A/m, power in W per metre of invariant width.

Results keep their evidence (the window, expected and found counts,
unresolved intervals, completeness, and each root's residual and limits) and
round-trip through a canonical, versioned JSON form. Equal inputs give equal
hashes, and equal inputs give bit-identical results on one platform.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from . import _native
from ._native import (
    DerivativesFailed,
    AccuracyUnavailable,
    RefinementFailed,
    EnumerationFailed,
    FieldsFailed,
    IntegrationFailed,
    InvalidInput,
    LaminaError,
    SchemaError,
    UnsupportedTermination,
)


class ModeAbsent(LaminaError):
    """The requested mode does not exist: the enumeration is certified complete
    and holds fewer modes of that family. This is physics, not a failure."""


class EnumerationIncomplete(LaminaError):
    """The enumeration is not certified complete, so a mode's existence or order
    cannot be decided. `gaps` holds the unresolved intervals and `completeness`
    the basis's completeness."""

    def __init__(self, message: str, completeness: str, gaps: tuple[Any, ...]) -> None:
        super().__init__(message)
        self.completeness = completeness
        self.gaps = gaps

__all__ = [
    "SCHEMA_VERSION",
    "CONVENTIONS",
    "Material",
    "SellmeierMaterial",
    "Lorentz",
    "DrudeLorentz",
    "Tabulated",
    "Rotation",
    "Diagonal",
    "Biaxial",
    "Uniaxial",
    "TensorMaterial",
    "Parameter",
    "GuidedSensitivity",
    "GroupIndex",
    "FieldIntegrals",
    "Layer",
    "Wall",
    "Pml",
    "Stack",
    "Refinement",
    "GuidedRequest",
    "GuidedInput",
    "Mode",
    "Gap",
    "GuidedBasis",
    "CountEvidence",
    "SolvedRegion",
    "CountRegion",
    "PowerNormalisation",
    "GuidedProfile",
    "Partial",
    "Slope",
    "LocalDerivatives",
    "PowerOverlap",
    "PowerOverlapSensitivity",
    "Reciprocity",
    "LocalCoupling",
    "FieldProjection",
    "DEFINITIONS",
    "BetaWindow",
    "ChartWindow",
    "ModalBasisInput",
    "UnresolvedRegion",
    "BasisMode",
    "ModalBasis",
    "PartialModalBasis",
    "ModalProfile",
    "BasisPairing",
    "ExteriorWave",
    "BasisProjection",
    "BasisLocalCoupling",
    "enumerate_guided_modes",
    "modal_basis",
    "chart_window_covering",
    "basis_pairing",
    "power_overlap",
    "power_overlap_sensitivity",
    "reciprocity",
    "LaminaError",
    "SchemaError",
    "InvalidInput",
    "ModeAbsent",
    "TrackedMode",
    "ModeContinuation",
    "GuidedSweep",
    "track_guided_modes",
    "sweep_wavelength",
    "EnumerationIncomplete",
    "UnsupportedTermination",
    "EnumerationFailed",
    "FieldsFailed",
    "DerivativesFailed",
    "IntegrationFailed",
    "AccuracyUnavailable",
    "RefinementFailed",
    "BetaRefinement",
    "BetaRefinementSource",
    "BetaRefinementRun",
    "AccuracyComponent",
    "BetaAccuracyEvidence",
    "BetaAccuracy",
]

SCHEMA_VERSION: int = _native.SCHEMA_VERSION
CONVENTIONS: Mapping[str, str] = MappingProxyType(json.loads(_native.conventions()))

_INPUT_SCHEMA = "lamina.guided_input"


def _c(pair: Sequence[float]) -> complex:
    return complex(pair[0], pair[1])


def _pair(z: complex) -> list[float]:
    return [float(z.real), float(z.imag)]


def _opt_c(pair: Sequence[float] | None) -> complex | None:
    return None if pair is None else _c(pair)


def _opt_pair(z: complex | None) -> list[float] | None:
    return None if z is None else _pair(z)


def _dumps(d: Mapping[str, Any]) -> str:
    try:
        return json.dumps(d, allow_nan=False)
    except ValueError as error:
        raise InvalidInput(f"values must be finite: {error}") from None


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _opt_array(values: Sequence[float] | None) -> np.ndarray | None:
    return None if values is None else _readonly(np.asarray(values, dtype=float))


def _opt_list(a: np.ndarray | None) -> list[float] | None:
    return None if a is None else a.tolist()


class _Record:
    """Serialisation, equality and hashing through the canonical form."""

    _kind: str

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_json(self) -> str:
        """Canonical JSON: equal records give equal strings."""
        return _native.canonical_json(self._kind, _dumps(self.to_dict()))

    def canonical_hash(self) -> str:
        """SHA-256 (hex) of the canonical JSON."""
        return _native.canonical_hash(self._kind, _dumps(self.to_dict()))

    @classmethod
    def from_json(cls, text: str):
        """Parse a serialised record, checking its schema, version and conventions."""
        canonical = _native.canonical_json(cls._kind, text)
        return cls.from_dict(json.loads(canonical))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]):
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self.to_json() == other.to_json()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return int(self.canonical_hash()[:16], 16)


# ---------------------------------------------------------------- inputs


@dataclass(frozen=True, eq=False)
class Material:
    """A constant, real, positive relative permittivity and permeability."""

    relative_permittivity: float
    relative_permeability: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_permittivity", float(self.relative_permittivity))
        object.__setattr__(self, "relative_permeability", float(self.relative_permeability))

    @property
    def refractive_index(self) -> float:
        return math.sqrt(self.relative_permittivity * self.relative_permeability)

    @classmethod
    def from_index(cls, n: float) -> Material:
        """A nonmagnetic material of real refractive index `n`: ε = n².

        A bare number given as a material is a relative permittivity, not an
        index: `Stack(left=1.444**2, ...)` or `Material.from_index(1.444)`."""
        n = float(n)
        if not (math.isfinite(n) and n > 0):
            raise InvalidInput(f"a refractive index must be finite and positive, got {n}")
        return cls(n * n)

    def refractive_index_at(self, wavelength_m: float) -> float:
        return self.refractive_index

    def model_dict(self) -> dict[str, Any]:
        """The tagged scalar model."""
        return {
            "kind": "constant",
            "relative_permittivity": self.relative_permittivity,
            "relative_permeability": self.relative_permeability,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "isotropic", "model": self.model_dict()}

    @classmethod
    def from_model_dict(cls, d: Mapping[str, Any]) -> Material:
        return cls(d["relative_permittivity"], d["relative_permeability"])

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Material) and self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash((self.relative_permittivity, self.relative_permeability))


@dataclass(frozen=True)
class SellmeierMaterial:
    """A dispersive dielectric: ε(λ) = constant + Σ Bⱼ λ² / (λ² − λⱼ²), μ = 1.

    `terms` holds `(Bⱼ, λⱼ in metres)` pairs. No pole may sit at the operating
    wavelength.
    """

    constant: float
    terms: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "constant", float(self.constant))
        object.__setattr__(self, "terms", tuple((float(b), float(p)) for b, p in self.terms))

    def relative_permittivity_at(self, wavelength_m: float) -> float:
        l2 = wavelength_m * wavelength_m
        return self.constant + sum(b * l2 / (l2 - p * p) for b, p in self.terms)

    def refractive_index_at(self, wavelength_m: float) -> float:
        return math.sqrt(self.relative_permittivity_at(wavelength_m))

    def model_dict(self) -> dict[str, Any]:
        """The tagged scalar model."""
        return {
            "kind": "sellmeier",
            "sellmeier": {
                "constant": self.constant,
                "terms": [{"coefficient": b, "pole_wavelength_m": p} for b, p in self.terms],
            },
            "relative_permeability": 1.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "isotropic", "model": self.model_dict()}

    @classmethod
    def from_model_dict(cls, d: Mapping[str, Any]) -> SellmeierMaterial:
        s = d["sellmeier"]
        return cls(s["constant"], tuple((t["coefficient"], t["pole_wavelength_m"]) for t in s["terms"]))


@dataclass(frozen=True)
class Lorentz:
    """A Lorentz dielectric: ε(k0) = ε∞ + Σ Δεⱼ Ωⱼ² / (Ωⱼ² − k0² − i Γⱼ k0), μ = 1.

    `oscillators` holds `(Δεⱼ, Ωⱼ, Γⱼ)` with the resonance Ωⱼ and damping Γⱼ as
    angular wavenumbers k0 = ω/c in rad/m. An undamped resonance may not sit at
    the operating wavelength. A damped model is lossy: guided enumeration
    refuses it.
    """

    epsilon_infinity: float
    oscillators: tuple[tuple[float, float, float], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "epsilon_infinity", float(self.epsilon_infinity))
        object.__setattr__(self, "oscillators", _oscillators(self.oscillators))

    def relative_permittivity_at(self, wavelength_m: float) -> complex:
        return self.epsilon_infinity + _lorentz_sum(self.oscillators, 2.0 * math.pi / wavelength_m)

    def _epsilon_mu(self, wavelength_m: float) -> tuple[complex, complex]:
        return self.relative_permittivity_at(wavelength_m), 1.0

    def model_dict(self) -> dict[str, Any]:
        return {
            "kind": "lorentz",
            "epsilon_infinity": self.epsilon_infinity,
            "oscillators": _oscillator_dicts(self.oscillators),
            "relative_permeability": 1.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "isotropic", "model": self.model_dict()}

    @classmethod
    def from_model_dict(cls, d: Mapping[str, Any]) -> Lorentz:
        return cls(d["epsilon_infinity"], _oscillators_from(d["oscillators"]))


@dataclass(frozen=True)
class DrudeLorentz:
    """A Drude–Lorentz conductor: ε(k0) = ε∞ − Ωp² / (k0² + i Γ k0) + Σ Δεⱼ Ωⱼ² /
    (Ωⱼ² − k0² − i Γⱼ k0), μ = 1, with the plasma Ωp and every damping and
    resonance as angular wavenumbers in rad/m."""

    epsilon_infinity: float
    plasma_rad_per_m: float
    damping_rad_per_m: float
    oscillators: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        for name in ("epsilon_infinity", "plasma_rad_per_m", "damping_rad_per_m"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "oscillators", _oscillators(self.oscillators))

    def relative_permittivity_at(self, wavelength_m: float) -> complex:
        k = 2.0 * math.pi / wavelength_m
        drude = self.plasma_rad_per_m**2 / (k * k + 1j * self.damping_rad_per_m * k)
        return self.epsilon_infinity - drude + _lorentz_sum(self.oscillators, k)

    def _epsilon_mu(self, wavelength_m: float) -> tuple[complex, complex]:
        return self.relative_permittivity_at(wavelength_m), 1.0

    def model_dict(self) -> dict[str, Any]:
        return {
            "kind": "drude_lorentz",
            "epsilon_infinity": self.epsilon_infinity,
            "plasma_rad_per_m": self.plasma_rad_per_m,
            "damping_rad_per_m": self.damping_rad_per_m,
            "oscillators": _oscillator_dicts(self.oscillators),
            "relative_permeability": 1.0,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "isotropic", "model": self.model_dict()}

    @classmethod
    def from_model_dict(cls, d: Mapping[str, Any]) -> DrudeLorentz:
        return cls(
            d["epsilon_infinity"],
            d["plasma_rad_per_m"],
            d["damping_rad_per_m"],
            _oscillators_from(d["oscillators"]),
        )


@dataclass(frozen=True)
class Tabulated:
    """A complex relative permittivity tabulated at ascending wavelengths (m),
    interpolated linearly in k0 and held constant at its value at the operating
    wavelength, which must lie inside the table. It has no wavelength
    dispersion, so a wavelength sensitivity or a group index is `InvalidInput`.
    """

    wavelength_m: tuple[float, ...]
    relative_permittivity: tuple[complex, ...]
    relative_permeability: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "wavelength_m", tuple(float(w) for w in self.wavelength_m))
        object.__setattr__(self, "relative_permittivity", tuple(complex(e) for e in self.relative_permittivity))
        object.__setattr__(self, "relative_permeability", float(self.relative_permeability))

    def relative_permittivity_at(self, wavelength_m: float) -> complex:
        k = 2.0 * math.pi / np.asarray(self.wavelength_m)[::-1]
        values = np.asarray(self.relative_permittivity)[::-1]
        x = 2.0 * math.pi / wavelength_m
        return complex(np.interp(x, k, values.real) + 1j * np.interp(x, k, values.imag))

    def _epsilon_mu(self, wavelength_m: float) -> tuple[complex, complex]:
        return self.relative_permittivity_at(wavelength_m), self.relative_permeability

    def model_dict(self) -> dict[str, Any]:
        return {
            "kind": "tabulated",
            "wavelength_m": list(self.wavelength_m),
            "relative_permittivity": [_pair(e) for e in self.relative_permittivity],
            "relative_permeability": self.relative_permeability,
        }

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "isotropic", "model": self.model_dict()}

    @classmethod
    def from_model_dict(cls, d: Mapping[str, Any]) -> Tabulated:
        return cls(
            tuple(d["wavelength_m"]),
            tuple(_c(e) for e in d["relative_permittivity"]),
            d["relative_permeability"],
        )


def _oscillators(o: Sequence[Sequence[float]]) -> tuple[tuple[float, float, float], ...]:
    return tuple((float(d), float(r), float(g)) for d, r, g in o)


def _oscillator_dicts(o: Sequence[tuple[float, float, float]]) -> list[dict[str, float]]:
    return [{"delta_epsilon": d, "resonance_rad_per_m": r, "damping_rad_per_m": g} for d, r, g in o]


def _oscillators_from(o: Sequence[Mapping[str, float]]) -> tuple[tuple[float, float, float], ...]:
    return tuple((x["delta_epsilon"], x["resonance_rad_per_m"], x["damping_rad_per_m"]) for x in o)


def _lorentz_sum(o: Sequence[tuple[float, float, float]], k: float) -> complex:
    return sum(d * r * r / (r * r - k * k - 1j * g * k) for d, r, g in o)


ScalarModel = Material | SellmeierMaterial | Lorentz | DrudeLorentz | Tabulated
_SCALAR_TYPES = (Material, SellmeierMaterial, Lorentz, DrudeLorentz, Tabulated)


def _model(m: ScalarModel | float) -> ScalarModel:
    return m if isinstance(m, _SCALAR_TYPES) else Material(float(m))


def _scalar_epsilon_mu(m: ScalarModel, wavelength_m: float) -> tuple[complex, complex]:
    if isinstance(m, Material):
        return m.relative_permittivity, m.relative_permeability
    if isinstance(m, SellmeierMaterial):
        return m.relative_permittivity_at(wavelength_m), 1.0
    return m._epsilon_mu(wavelength_m)


_Matrix = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _matrix(m: Any) -> _Matrix:
    rows = [[float(v) for v in row] for row in m]
    if len(rows) != 3 or any(len(r) != 3 for r in rows):
        raise InvalidInput("a rotation is a 3×3 matrix")
    return tuple(tuple(r) for r in rows)  # type: ignore[return-value]


@dataclass(frozen=True)
class Rotation:
    """A proper rotation R from a material's own frame (axes a, b, c) to the
    stack frame (x, y, z): column k holds the stack-frame components of
    material axis k, and T_stack = R T Rᵀ. Only the matrix is recorded; the
    constructors resolve angles to it, with exact entries at quarter turns.
    A matrix that is not orthonormal with determinant +1 (to 1e-12) is
    `InvalidInput` when a stack using it is resolved."""

    matrix: _Matrix

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", _matrix(self.matrix))

    @classmethod
    def identity(cls) -> Rotation:
        return cls(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))

    @classmethod
    def from_matrix(cls, matrix: Any) -> Rotation:
        return cls(_matrix(matrix))

    @classmethod
    def from_euler(cls, alpha: float, beta: float, gamma: float) -> Rotation:
        """Intrinsic z-y′-z″ Euler angles in radians: R = R_z(α) R_y(β) R_z(γ)."""
        return cls(_native.rotation_from_euler(float(alpha), float(beta), float(gamma)))

    @classmethod
    def from_optic_axis(cls, theta: float, phi: float = 0.0) -> Rotation:
        """The minimal rotation taking the material c axis onto (sin θ cos φ,
        sin θ sin φ, cos θ): θ from the stack normal z, φ from x towards y,
        in radians. With φ = 0 it turns about y and leaves y invariant."""
        return cls(_native.rotation_from_optic_axis(float(theta), float(phi)))

    def to_list(self) -> list[list[float]]:
        return [list(r) for r in self.matrix]

    def as_array(self) -> np.ndarray:
        return _readonly(np.array(self.matrix, dtype=float))


def _rotation(r: Rotation | Any | None) -> Rotation:
    if r is None:
        return Rotation.identity()
    return r if isinstance(r, Rotation) else Rotation.from_matrix(r)


@dataclass(frozen=True)
class Diagonal:
    """A medium with one scalar model on each stack axis x, y and z: ε and μ
    diagonal in the stack frame."""

    x: ScalarModel
    y: ScalarModel
    z: ScalarModel

    def __post_init__(self) -> None:
        for axis in "xyz":
            object.__setattr__(self, axis, _model(getattr(self, axis)))

    def _tensors(self, wavelength_m: float) -> tuple[np.ndarray, np.ndarray]:
        v = [_scalar_epsilon_mu(m, wavelength_m) for m in (self.x, self.y, self.z)]
        return np.diag([e for e, _ in v]).astype(complex), np.diag([u for _, u in v]).astype(complex)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "diagonal", "x": self.x.model_dict(), "y": self.y.model_dict(), "z": self.z.model_dict()}


@dataclass(frozen=True)
class Biaxial:
    """A medium with one scalar model on each principal axis a, b, c, oriented
    in the stack frame by `rotation` (identity by default). The region's class,
    diagonal or full, and its separability follow from the rotation's exact
    entries."""

    a: ScalarModel
    b: ScalarModel
    c: ScalarModel
    rotation: Rotation = field(default_factory=Rotation.identity)

    def __post_init__(self) -> None:
        for axis in "abc":
            object.__setattr__(self, axis, _model(getattr(self, axis)))
        object.__setattr__(self, "rotation", _rotation(self.rotation))

    def _tensors(self, wavelength_m: float) -> tuple[np.ndarray, np.ndarray]:
        v = [_scalar_epsilon_mu(m, wavelength_m) for m in (self.a, self.b, self.c)]
        r = self.rotation.as_array()
        return tuple(r @ np.diag([p[f] for p in v]).astype(complex) @ r.T for f in (0, 1))  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "full",
            "material": {
                "kind": "principal",
                "a": self.a.model_dict(),
                "b": self.b.model_dict(),
                "c": self.c.model_dict(),
            },
            "rotation": self.rotation.to_list(),
        }


def Uniaxial(
    ordinary: ScalarModel | float,
    extraordinary: ScalarModel | float,
    rotation: Rotation | Any | None = None,
    *,
    optic_axis: tuple[float, float] | None = None,
) -> Biaxial:
    """A uniaxial medium: the ordinary model on axes a and b, the
    extraordinary model on the optic axis c, oriented by `rotation` or by
    `optic_axis=(θ, φ)` (see `Rotation.from_optic_axis`)."""
    if optic_axis is not None:
        if rotation is not None:
            raise InvalidInput("give a rotation or an optic axis, not both")
        rotation = Rotation.from_optic_axis(*optic_axis)
    return Biaxial(ordinary, ordinary, extraordinary, _rotation(rotation))


def _tensor(t: Any) -> tuple[tuple[complex, ...], ...]:
    a = np.asarray(t, dtype=complex)
    if a.shape != (3, 3):
        raise InvalidInput("a constitutive tensor is 3×3")
    return tuple(tuple(complex(v) for v in row) for row in a)


_IDENTITY_TENSOR = ((1 + 0j, 0j, 0j), (0j, 1 + 0j, 0j), (0j, 0j, 1 + 0j))


@dataclass(frozen=True)
class TensorMaterial:
    """Constant complex relative permittivity and permeability tensors in the
    material's own frame, oriented in the stack frame by `rotation`. The class
    is full whatever the entries."""

    relative_permittivity: Any
    relative_permeability: Any = _IDENTITY_TENSOR
    rotation: Rotation = field(default_factory=Rotation.identity)

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative_permittivity", _tensor(self.relative_permittivity))
        object.__setattr__(self, "relative_permeability", _tensor(self.relative_permeability))
        object.__setattr__(self, "rotation", _rotation(self.rotation))

    def _tensors(self, wavelength_m: float) -> tuple[np.ndarray, np.ndarray]:
        r = self.rotation.as_array()
        return tuple(  # type: ignore[return-value]
            r @ np.array(t) @ r.T for t in (self.relative_permittivity, self.relative_permeability)
        )

    def to_dict(self) -> dict[str, Any]:
        def rows(t: tuple[tuple[complex, ...], ...]) -> list[list[list[float]]]:
            return [[_pair(v) for v in row] for row in t]

        return {
            "kind": "full",
            "material": {
                "kind": "tensor",
                "relative_permittivity": rows(self.relative_permittivity),
                "relative_permeability": rows(self.relative_permeability),
            },
            "rotation": self.rotation.to_list(),
        }


AnyMaterial = ScalarModel | Diagonal | Biaxial | TensorMaterial
_MATERIAL_TYPES = (*_SCALAR_TYPES, Diagonal, Biaxial, TensorMaterial)


def _material(m: AnyMaterial | float) -> AnyMaterial:
    return m if isinstance(m, _MATERIAL_TYPES) else Material(float(m))


def _material_tensors(m: AnyMaterial, wavelength_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Stack-frame ε and μ at a wavelength."""
    if isinstance(m, _SCALAR_TYPES):
        e, u = _scalar_epsilon_mu(m, wavelength_m)
        return np.eye(3) * complex(e), np.eye(3) * complex(u)
    return m._tensors(wavelength_m)


def _index_bound(m: AnyMaterial, wavelength_m: float) -> float:
    """√(λmax(ε) λmax(μ)) of the Hermitian parts: no guided mode lies above k0
    times its largest value over the stack."""
    product = 1.0
    for t in _material_tensors(m, wavelength_m):
        product *= max(float(np.linalg.eigvalsh(0.5 * (t + t.conj().T)).max()), 0.0)
    return math.sqrt(product)


_SCALAR_MODELS: dict[str, Any] = {
    "constant": Material,
    "sellmeier": SellmeierMaterial,
    "lorentz": Lorentz,
    "drude_lorentz": DrudeLorentz,
    "tabulated": Tabulated,
}


def _model_from_dict(d: Mapping[str, Any]) -> Any:
    """A scalar model from its tagged form."""
    try:
        return _SCALAR_MODELS[d["kind"]].from_model_dict(d)
    except KeyError:
        raise SchemaError(f"unknown scalar model {d.get('kind')!r}") from None


def _material_from_dict(d: Mapping[str, Any]) -> AnyMaterial:
    kind = d.get("kind")
    if kind == "isotropic":
        return _model_from_dict(d["model"])
    if kind == "diagonal":
        return Diagonal(*(_model_from_dict(d[a]) for a in "xyz"))
    if kind == "full":
        material, rotation = d["material"], Rotation.from_matrix(d["rotation"])
        if material.get("kind") == "principal":
            return Biaxial(*(_model_from_dict(material[a]) for a in "abc"), rotation)
        if material.get("kind") == "tensor":
            return TensorMaterial(
                [[_c(v) for v in row] for row in material["relative_permittivity"]],
                [[_c(v) for v in row] for row in material["relative_permeability"]],
                rotation,
            )
    raise SchemaError(f"unknown material kind {kind!r}")


@dataclass(frozen=True, eq=False)
class Layer:
    """A finite layer of the stack."""

    material: AnyMaterial
    thickness_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "material", _material(self.material))
        object.__setattr__(self, "thickness_m", float(self.thickness_m))

    def to_dict(self) -> dict[str, Any]:
        return {"material": self.material.to_dict(), "thickness_m": self.thickness_m}

    @classmethod
    def from_index(cls, n: float, thickness_m: float) -> Layer:
        """A nonmagnetic layer of real refractive index `n` (ε = n²). A bare
        number given as a layer material is a permittivity, not an index."""
        return cls(Material.from_index(n), thickness_m)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Layer:
        return cls(_material_from_dict(d["material"]), d["thickness_m"])


@dataclass(frozen=True)
class Wall:
    """A perfect electric (`"pec"`) or perfect magnetic (`"pmc"`) wall at absolute
    `z_m` in the stack frame (z = 0 at the first interface).

    A PEC wall makes the tangential electric field vanish, a PMC wall the tangential
    magnetic field. The exterior material fills the gap between the wall and the stack.
    """

    kind: Literal["pec", "pmc"]
    z_m: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "z_m", float(self.z_m))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "wall", "type": self.kind, "z_m": self.z_m}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> Wall | None:
        """A wall, or None for an open side (absent or `{"kind": "open"}`)."""
        if d is None or d.get("kind") == "open":
            return None
        return cls(d["type"], d["z_m"])


@dataclass(frozen=True)
class Pml:
    """A perfectly matched layer of the exterior material, backed by a `"pec"` or
    `"pmc"` wall.

    It starts at absolute `start_z_m` in the stack frame and extends outward, away from
    the layers, by `thickness_m`. With ζ the outward distance into it, the complex
    stretch is s(ζ) = 1 + strength (ζ/thickness)^order, with order ≥ 0, Re strength ≥ 0
    and Im strength > 0. Every field is required.
    """

    start_z_m: float
    thickness_m: float
    order: float
    strength: complex
    backing: Literal["pec", "pmc"]

    def __post_init__(self) -> None:
        for name in ("start_z_m", "thickness_m", "order", "strength"):
            if getattr(self, name) is None:
                raise InvalidInput(f"Pml {name} is required")
        object.__setattr__(self, "start_z_m", float(self.start_z_m))
        object.__setattr__(self, "thickness_m", float(self.thickness_m))
        object.__setattr__(self, "order", float(self.order))
        object.__setattr__(self, "strength", complex(self.strength))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "pml",
            "start_z_m": self.start_z_m,
            "thickness_m": self.thickness_m,
            "profile": {"kind": "polynomial", "order": self.order, "strength": _pair(self.strength)},
            "backing": self.backing,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Pml:
        profile = d["profile"]
        return cls(d["start_z_m"], d["thickness_m"], profile["order"], _c(profile["strength"]), d["backing"])


def _termination_from_dict(d: Mapping[str, Any] | None) -> Wall | Pml | None:
    """A wall, a PML, or None for an open side."""
    return Pml.from_dict(d) if d is not None and d.get("kind") == "pml" else Wall.from_dict(d)


@dataclass(frozen=True, eq=False)
class Stack:
    """A planar multilayer: left exterior, finite layers along +z, right exterior.

    Materials may be given as a scalar model (`Material`, `SellmeierMaterial`, `Lorentz`,
    `DrudeLorentz`, `Tabulated`), a tensor material (`Diagonal`, `Biaxial`, `Uniaxial(...)`,
    `TensorMaterial`), or a relative permittivity.
    Layers may be given as a `Layer` or as a `(material, thickness_m)` pair. Each side is
    open (None) or closed by a `Wall` or a `Pml` on or outside its outermost interface.
    """

    left: AnyMaterial
    layers: tuple[Layer, ...]
    right: AnyMaterial
    left_termination: Wall | Pml | None = None
    right_termination: Wall | Pml | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "left", _material(self.left))
        object.__setattr__(self, "right", _material(self.right))
        layers = tuple(
            layer if isinstance(layer, Layer) else Layer(_material(layer[0]), layer[1])
            for layer in self.layers
        )
        object.__setattr__(self, "layers", layers)

    @property
    def interfaces_m(self) -> np.ndarray:
        """Interface positions, with the first at z = 0."""
        return _readonly(np.concatenate([[0.0], np.cumsum([l.thickness_m for l in self.layers])]))

    def max_refractive_index(self, wavelength_m: float) -> float:
        """The largest √(λmax(ε) λmax(μ)) over the regions: an upper bound on
        the effective index of a guided mode."""
        materials = (self.left, self.right, *(l.material for l in self.layers))
        return max(_index_bound(m, wavelength_m) for m in materials)

    def constitutive_tensors(self, wavelength_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lab-frame ε, μ and structural-isotropy flags at a fixed wavelength (m).

        Regions are ordered left exterior, finite layers, right exterior. ε and μ
        are complex128 arrays of shape (regions, 3, 3); flags have shape (regions,).
        Values are sampled by the existing native material/rotation implementation.
        The returned arrays are read-only snapshots, with no derivative claim.
        Geometry and terminations remain properties of this Stack.
        """
        data = json.loads(_native.stack_constitutive_tensors(_dumps(self.to_dict()), float(wavelength_m)))
        def tensors(rows: Any) -> np.ndarray:
            a = np.asarray(rows, dtype=np.float64)
            value = np.ascontiguousarray(a[..., 0] + 1j * a[..., 1], dtype=np.complex128)
            return np.frombuffer(value.tobytes(), dtype=np.complex128).reshape(value.shape)
        flags = np.asarray(data["isotropic"], dtype=np.bool_)
        return tensors(data["epsilon"]), tensors(data["mu"]), np.frombuffer(flags.tobytes(), dtype=np.bool_)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "left": self.left.to_dict(),
            "layers": [l.to_dict() for l in self.layers],
            "right": self.right.to_dict(),
        }
        for side in ("left_termination", "right_termination"):
            termination = getattr(self, side)
            if termination is not None:
                d[side] = termination.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Stack:
        return cls(
            _material_from_dict(d["left"]),
            tuple(Layer.from_dict(l) for l in d["layers"]),
            _material_from_dict(d["right"]),
            _termination_from_dict(d.get("left_termination")),
            _termination_from_dict(d.get("right_termination")),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Stack) and self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        return hash(json.dumps(self.to_dict()))


_DEFAULT_REFINEMENT = json.loads(_native.default_refinement())


@dataclass(frozen=True)
class Refinement:
    """Root-correction controls.

    A root is accepted when its Newton correction in lamina-mode's native
    coordinate is within `native_atol + native_rtol * |z|` and its residual is
    within `residual_atol + residual_rtol * k0`. The characteristic is linear
    in wavenumber, so the k0-relative limit means the same at every device
    scale. The native tolerances and budgets default to lamina-mode's.
    """

    residual_atol: float = _DEFAULT_REFINEMENT["residual_atol"]
    residual_rtol: float = _DEFAULT_REFINEMENT["residual_rtol"]
    native_atol: float = _DEFAULT_REFINEMENT["native_atol"]
    native_rtol: float = _DEFAULT_REFINEMENT["native_rtol"]
    max_updates: int = _DEFAULT_REFINEMENT["max_updates"]
    max_backtracks: int = _DEFAULT_REFINEMENT["max_backtracks"]
    max_evaluations: int = _DEFAULT_REFINEMENT["max_evaluations"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "residual_atol": float(self.residual_atol),
            "residual_rtol": float(self.residual_rtol),
            "native_atol": float(self.native_atol),
            "native_rtol": float(self.native_rtol),
            "max_updates": int(self.max_updates),
            "max_backtracks": int(self.max_backtracks),
            "max_evaluations": int(self.max_evaluations),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Refinement:
        return cls(**d)


@dataclass(frozen=True)
class GuidedRequest:
    """What to enumerate: one wavelength, family and direction.

    `family` is "TE" or "TM" for one polarisation of a separable stack, or
    "all" (the default) for every mode, counted on the coupled TE/TM channel
    and labelled TE, TM or hybrid.

    `abs_beta_rad_per_m` is the open interval of |beta| to search. When it is
    None, `enumerate_guided_modes` searches from 0 to just above the highest
    material light line and records the resolved window in the result's input.
    `phase_tolerance` is in cycles of pi, as in lamina-mode. When
    `cutoff_margin_rad_per_m` is None it resolves to 1e-5 rad/m for TE and TM
    and to 1e-6 k0 for every mode, whose count by the argument principle needs
    clearance from the branch point at the light line.
    """

    wavelength_m: float
    family: Literal["TE", "TM", "all"] = "all"
    direction: Literal["forward", "backward"] = "forward"
    abs_beta_rad_per_m: tuple[float, float] | None = None
    cutoff_margin_rad_per_m: float | None = None
    phase_tolerance: float = 1e-10
    max_subdivisions: int = 1000
    refinement: Refinement = field(default_factory=Refinement)

    @property
    def k0_rad_per_m(self) -> float:
        return 2.0 * math.pi / self.wavelength_m

    def _cutoff_margin(self) -> float:
        if self.cutoff_margin_rad_per_m is not None:
            return self.cutoff_margin_rad_per_m
        if self.family != "all":
            return 1e-5
        try:
            return 1e-6 * self.k0_rad_per_m
        except (TypeError, ZeroDivisionError):
            return 1e-5  # left to the native validation, which names the bad wavelength

    def to_dict(self) -> dict[str, Any]:
        if self.abs_beta_rad_per_m is None:
            raise InvalidInput("abs_beta_rad_per_m must be resolved before serialisation")
        lo, hi = self.abs_beta_rad_per_m
        return {
            "wavelength_m": float(self.wavelength_m),
            "family": self.family,
            "direction": self.direction,
            "abs_beta_rad_per_m": [float(lo), float(hi)],
            "cutoff_margin_rad_per_m": float(self._cutoff_margin()),
            "phase_tolerance": float(self.phase_tolerance),
            "max_subdivisions": int(self.max_subdivisions),
            "refinement": self.refinement.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuidedRequest:
        return cls(
            wavelength_m=d["wavelength_m"],
            family=d["family"],
            direction=d["direction"],
            abs_beta_rad_per_m=tuple(d["abs_beta_rad_per_m"]),
            cutoff_margin_rad_per_m=d["cutoff_margin_rad_per_m"],
            phase_tolerance=d["phase_tolerance"],
            max_subdivisions=d["max_subdivisions"],
            refinement=Refinement.from_dict(d["refinement"]),
        )


@dataclass(frozen=True, eq=False)
class GuidedInput(_Record):
    """A stack and a resolved request: the canonical input of an enumeration."""

    stack: Stack
    request: GuidedRequest
    _kind = "guided_input"

    @classmethod
    def resolve(cls, stack: Stack, request: GuidedRequest) -> GuidedInput:
        """Fill a default |beta| window and validate."""
        if request.abs_beta_rad_per_m is None:
            try:
                upper = 1.01 * request.k0_rad_per_m * stack.max_refractive_index(request.wavelength_m)
            except (ValueError, ZeroDivisionError, OverflowError, TypeError, np.linalg.LinAlgError):
                # Left to the native validation below, which names the bad value.
                upper = 1.0
            request = GuidedRequest(**{**request.__dict__, "abs_beta_rad_per_m": (0.0, upper)})
        resolved = cls(stack, request)
        canonical = _native.normalise_input(_dumps(resolved.to_dict()))
        return cls.from_dict(json.loads(canonical))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _INPUT_SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "stack": self.stack.to_dict(),
            "request": self.request.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuidedInput:
        return cls(Stack.from_dict(d["stack"]), GuidedRequest.from_dict(d["request"]))


# ---------------------------------------------------------------- results


@dataclass(frozen=True)
class Mode:
    """One accepted guided root, with its numerical evidence."""

    index: int
    beta_rad_per_m: complex
    n_eff: complex
    label: Literal["TE", "TM", "hybrid"]
    degenerate_group: int | None
    native_coordinate: complex
    characteristic_value: complex
    characteristic_derivative: complex
    residual: float
    residual_limit: float
    correction: float | None
    correction_limit: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "beta_rad_per_m": _pair(self.beta_rad_per_m),
            "n_eff": _pair(self.n_eff),
            "label": self.label,
            "degenerate_group": self.degenerate_group,
            "native_coordinate": _pair(self.native_coordinate),
            "characteristic_value": _pair(self.characteristic_value),
            "characteristic_derivative": _pair(self.characteristic_derivative),
            "residual": self.residual,
            "residual_limit": self.residual_limit,
            "correction": self.correction,
            "correction_limit": self.correction_limit,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Mode:
        return cls(
            d["index"],
            _c(d["beta_rad_per_m"]),
            _c(d["n_eff"]),
            d["label"],
            d["degenerate_group"],
            _c(d["native_coordinate"]),
            _c(d["characteristic_value"]),
            _c(d["characteristic_derivative"]),
            d["residual"],
            d["residual_limit"],
            d["correction"],
            d["correction_limit"],
        )


@dataclass(frozen=True)
class Gap:
    """An unresolved |beta| interval and its cause."""

    abs_beta_rad_per_m: tuple[float, float]
    expected: int | None
    cause: str
    detail: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "abs_beta_rad_per_m": list(self.abs_beta_rad_per_m),
            "expected": self.expected,
            "cause": self.cause,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Gap:
        return cls(tuple(d["abs_beta_rad_per_m"]), d["expected"], d["cause"], d["detail"])


def _tensor_array(rows: Sequence[Sequence[Sequence[float]]]) -> np.ndarray:
    return _readonly(np.array([[_c(v) for v in row] for row in rows], dtype=complex))


@dataclass(frozen=True, eq=False)
class SolvedRegion:
    """A region as solved: its class ("isotropic", "diagonal" or "full") and
    whether TE and TM decouple in it, both derived from its model and the
    exact entries of its rotation, and its stack-frame ε and μ (3×3 complex)
    at the operating wavelength."""

    region_class: Literal["isotropic", "diagonal", "full"]
    separable: bool
    relative_permittivity: np.ndarray
    relative_permeability: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        def rows(t: np.ndarray) -> list[list[list[float]]]:
            return [[_pair(v) for v in row] for row in t]

        return {
            "class": self.region_class,
            "separable": self.separable,
            "relative_permittivity": rows(self.relative_permittivity),
            "relative_permeability": rows(self.relative_permeability),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> SolvedRegion:
        return cls(
            d["class"],
            d["separable"],
            _tensor_array(d["relative_permittivity"]),
            _tensor_array(d["relative_permeability"]),
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SolvedRegion) and self.to_dict() == other.to_dict()


@dataclass(frozen=True)
class CountRegion:
    """The least margins over the sampled counting regions of an
    argument-principle count."""

    half_height_rad_per_m: float
    exterior_separation: float
    pair_margin: float
    gauge_conditioning: float
    samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_height_rad_per_m": self.half_height_rad_per_m,
            "exterior_separation": self.exterior_separation,
            "pair_margin": self.pair_margin,
            "gauge_conditioning": self.gauge_conditioning,
            "samples": self.samples,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CountRegion:
        return cls(**d)


@dataclass(frozen=True)
class CountEvidence:
    """Evidence of an argument-principle count: the counted β rectangles and
    the backend counted on each, the counting regions' margins, how far each
    end of the interval moved inside, per mode the field share outside its
    label's family, and on a separable stack the TE and TM counts of the
    interval."""

    channel: Literal["TE", "TM", "coupled"]
    rectangles_rad_per_m: tuple[_Rect, ...]
    count_backends: tuple[str, ...]
    region: CountRegion | None
    endpoint_shift_rad_per_m: tuple[float, float]
    off_family: tuple[float, ...]
    separable_counts: tuple[int | None, int | None] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "rectangles_rad_per_m": [[list(r[0]), list(r[1])] for r in self.rectangles_rad_per_m],
            "count_backends": list(self.count_backends),
            "region": None if self.region is None else self.region.to_dict(),
            "endpoint_shift_rad_per_m": list(self.endpoint_shift_rad_per_m),
            "off_family": list(self.off_family),
            "separable_counts": None if self.separable_counts is None else list(self.separable_counts),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> CountEvidence:
        counts = d["separable_counts"]
        return cls(
            d["channel"],
            tuple(_rect(r) for r in d["rectangles_rad_per_m"]),
            tuple(d["count_backends"]),
            None if d["region"] is None else CountRegion.from_dict(d["region"]),
            tuple(d["endpoint_shift_rad_per_m"]),
            tuple(d["off_family"]),
            None if counts is None else tuple(counts),
        )


@dataclass(frozen=True, eq=False)
class GuidedBasis(_Record):
    """The guided modes of one stack in one window, with their evidence.

    `completeness` is "complete" when every counted state in the eligible
    window has one accepted root, "partial" when some are unresolved, and
    "count_unknown" when the count failed. `count_method` is "oscillation"
    for TE or TM of a stack of isotropic and diagonal regions and
    "argument_principle" otherwise, with its `count_evidence`. Modes whose |β|
    lie within `degeneracy_gap_rad_per_m` of a neighbour share a
    `degenerate_group`. `regions` holds each region as solved (left exterior,
    layers, right exterior).
    """

    conventions: Mapping[str, str]
    assumption: str
    input: GuidedInput
    input_hash: str
    k0_rad_per_m: float
    light_line_rad_per_m: float
    upper_bound_rad_per_m: float
    eligible_rad_per_m: tuple[float, float] | None
    expected: int | None
    found: int
    completeness: Literal["complete", "partial", "count_unknown"]
    count_method: Literal["oscillation", "argument_principle"]
    count_evidence: CountEvidence | None
    degeneracy_gap_rad_per_m: float
    regions: tuple[SolvedRegion, ...]
    modes: tuple[Mode, ...]
    unresolved: tuple[Gap, ...]
    _kind = "guided_basis"

    @property
    def is_complete(self) -> bool:
        return self.completeness == "complete"

    @property
    def beta_rad_per_m(self) -> np.ndarray:
        return _readonly(np.array([m.beta_rad_per_m for m in self.modes], dtype=complex))

    @property
    def n_eff(self) -> np.ndarray:
        return _readonly(np.array([m.n_eff for m in self.modes], dtype=complex))

    @property
    def labels(self) -> tuple[str, ...]:
        """Each mode's label: "TE", "TM" or "hybrid"."""
        return tuple(m.label for m in self.modes)

    def mode(self, family: Literal["TE", "TM", "hybrid"], order: int) -> Mode:
        """The mode of `family` with the given `order` (0 the fundamental), in
        this basis's descending-|β| order.

        Raises `ModeAbsent` when the enumeration is certified complete and holds
        fewer modes of `family`: the mode does not exist. Raises
        `EnumerationIncomplete` when the answer is not certified: the count
        failed, or an unresolved gap lies above the candidate's |β| (where a
        higher mode of the family could hide), or the candidate is missing from
        an incomplete basis. A mode is never chosen by order alone.
        """
        if family not in ("TE", "TM", "hybrid"):
            raise InvalidInput(f'family must be "TE", "TM" or "hybrid", got {family!r}')
        order = int(order)
        if order < 0:
            raise InvalidInput(f"order must be non-negative, got {order}")
        of_family = [m for m in self.modes if m.label == family]
        candidate = of_family[order] if order < len(of_family) else None
        if self.is_complete:
            if candidate is None:
                raise ModeAbsent(
                    f"{family}{order} does not exist: the complete enumeration holds "
                    f"{len(of_family)} {family} mode(s)"
                )
            return candidate
        # Not certified: the order holds only if no gap lies above the candidate.
        if (
            self.completeness == "partial"
            and candidate is not None
            and all(g.abs_beta_rad_per_m[1] < abs(candidate.beta_rad_per_m) for g in self.unresolved)
        ):
            return candidate
        raise EnumerationIncomplete(
            f"{family}{order} cannot be certified: completeness is {self.completeness!r} "
            f"with {len(self.unresolved)} unresolved interval(s)",
            self.completeness,
            self.unresolved,
        )

    def power_fractions(self, mode_index: int) -> np.ndarray:
        """The fraction of one mode's power in each region (left exterior, layers,
        right exterior), from closed-form flux integrals; the fractions sum to
        one. Unlike `sensitivity(...).power_fractions`, this needs no parameter
        and holds for modes solved on the coupled channel."""
        flux = self.field_integrals(int(mode_index)).values[0].real
        return _readonly(flux / flux.sum())

    def continue_mode(
        self, mode_index: int, wavelengths_m: Sequence[float], radius: float = 1.0
    ) -> ModeContinuation:
        """Follow one mode along its own dispersion branch to each wavelength.

        The wavelengths must move monotonically away from this basis's wavelength.
        The basis must be complete: each station's search radius starts at half
        the distance to the mode's certified neighbours on the ladder, capped by
        `radius` (native chart units). It halves while a station's chart holds
        more than one root, with the step subdivided. If two roots cannot be
        separated above the minimum step, the continuation stops with
        `stop_kind == "neighbour_unresolved"` instead of jumping to a neighbour,
        and a step whose prediction could not be shown to stay clear of the
        neighbour stops with `"prediction_uncertain"`. A neighbour closer than the
        solver can resolve is reported as a stop before the first wavelength.

        This is identity along a branch, not a count. To know every mode at a
        wavelength, enumerate there (`sweep_wavelength` does both). Tabulated
        materials raise `InvalidInput`, as do modes of the coupled channel whose
        open exteriors are not isotropic.
        """
        text = self._solver().continue_mode(
            int(mode_index), [float(w) for w in wavelengths_m], float(radius)
        )
        return ModeContinuation.from_dict(json.loads(text))

    def n_eff_sensitivity(self, mode_index: int, parameter: Parameter) -> complex:
        """dn_eff/dp of one mode per the parameter's SI unit, from dβ/dp.

        At fixed wavelength dn_eff/dp = (dβ/dp)/k0. For `Parameter.wavelength()`,
        n_eff = βλ/(2π) also varies through k0: dn_eff/dλ = (dβ/dλ)/k0 + n_eff/λ.
        """
        s = self.sensitivity(mode_index, parameter)
        k0 = self.k0_rad_per_m
        rate = s.dbeta_rad_per_m / k0
        if parameter.kind == "wavelength":
            rate += (s.beta_rad_per_m / k0) / self.input.request.wavelength_m
        return complex(rate)

    def __len__(self) -> int:
        return len(self.modes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lamina.guided_basis",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "input": self.input.to_dict(),
            "input_hash": self.input_hash,
            "k0_rad_per_m": self.k0_rad_per_m,
            "light_line_rad_per_m": self.light_line_rad_per_m,
            "upper_bound_rad_per_m": self.upper_bound_rad_per_m,
            "eligible_rad_per_m": None if self.eligible_rad_per_m is None else list(self.eligible_rad_per_m),
            "expected": self.expected,
            "found": self.found,
            "completeness": self.completeness,
            "count_method": self.count_method,
            "count_evidence": None if self.count_evidence is None else self.count_evidence.to_dict(),
            "degeneracy_gap_rad_per_m": self.degeneracy_gap_rad_per_m,
            "regions": [r.to_dict() for r in self.regions],
            "modes": [m.to_dict() for m in self.modes],
            "unresolved": [g.to_dict() for g in self.unresolved],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuidedBasis:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            GuidedInput.from_dict(d["input"]),
            d["input_hash"],
            d["k0_rad_per_m"],
            d["light_line_rad_per_m"],
            d["upper_bound_rad_per_m"],
            None if d["eligible_rad_per_m"] is None else tuple(d["eligible_rad_per_m"]),
            d["expected"],
            d["found"],
            d["completeness"],
            d["count_method"],
            None if d["count_evidence"] is None else CountEvidence.from_dict(d["count_evidence"]),
            d["degeneracy_gap_rad_per_m"],
            tuple(SolvedRegion.from_dict(r) for r in d["regions"]),
            tuple(Mode.from_dict(m) for m in d["modes"]),
            tuple(Gap.from_dict(g) for g in d["unresolved"]),
        )

    def _solver(self) -> Any:
        native = self.__dict__.get("_native")
        if native is None:
            # A deserialised basis: re-solve its input and insist on the same result.
            native = _native.enumerate_guided_modes(self.input.to_json())
            if native.record_json() != self.to_json():
                raise LaminaError("re-solving the stored input did not reproduce this basis")
            object.__setattr__(self, "_native", native)
        return native

    def sample_fields(
        self, mode_index: int, z_m: Sequence[float] | np.ndarray, side: str = "+z"
    ) -> GuidedProfile:
        """Unit-power E and H of one mode at positions z (m) through the stack.

        `side` picks the one-sided limit of a sample exactly on an interface:
        "+z" (default) the region above it, "-z" the region below. Positions
        are compared with the interfaces in metres, so a position one ulp
        away from an interface is not on it.
        """
        z = _positions(z_m)
        text = self._solver().sample_fields(int(mode_index), z.tolist(), side)
        return GuidedProfile.from_dict(json.loads(text))

    def field_arrays(
        self,
        z_m: Sequence[float] | np.ndarray,
        modes: Sequence[int] | None = None,
        side: str = "+z",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Unit-power E (V/m) and H (A/m) of `modes` (default: all) at positions
        z (m), as complex128 arrays of shape (n_modes, n_points, 3), identical to
        `sample_fields` mode by mode. No JSON crosses the boundary, and the
        interpreter lock is released while fields are evaluated.

        `side` picks the one-sided limit of a sample exactly on an interface:
        "+z" (default) the region above it, "-z" the region below. Positions
        are compared with the interfaces in metres, so a position one ulp
        away from an interface is not on it.
        """
        return _field_arrays(self._solver(), z_m, self.modes if modes is None else modes, side)

    def local_derivatives(
        self, mode_index: int, thickness_layers: Sequence[int] = ()
    ) -> LocalDerivatives:
        """Characteristic partials in k0, beta and the chosen layer thicknesses,
        and the implicit slopes dbeta/dk0 and dbeta/d(thickness)."""
        text = self._solver().local_derivatives(int(mode_index), [int(i) for i in thickness_layers])
        return LocalDerivatives.from_dict(json.loads(text))

    def sensitivity(
        self,
        mode_index: int,
        parameter: Parameter,
        z_m: Sequence[float] | np.ndarray = (),
        frame: Literal["material_attached", "fixed_lab"] = "material_attached",
    ) -> GuidedSensitivity:
        """Total derivatives of one mode with respect to `parameter`: dβ/dp, the
        unit-power fields at z (m) and their derivatives in `frame`, and the
        regional power fractions with their derivatives."""
        z = np.ascontiguousarray(z_m, dtype=float).ravel()
        text = self._solver().sensitivity(
            int(mode_index), _dumps(parameter.to_dict()), z.tolist(), frame
        )
        return GuidedSensitivity.from_dict(json.loads(text))

    def group_index(self, mode_index: int, tolerance: float = 1e-8) -> GroupIndex:
        """The group index of one mode, certified by two independent estimates
        agreeing within `tolerance`; raises `DerivativesFailed` otherwise."""
        text = self._solver().group_index(int(mode_index), float(tolerance))
        return GroupIndex.from_dict(json.loads(text))


    def refine_beta(self, mode_index: int, relative_tolerance: float = 0.01,
                    absolute_tolerance_rad_per_m: float = 0.0,
                    matching_z_m: float | None = None, max_updates: int = 16) -> BetaRefinement:
        """Explicit physical-beta finishing with separately retained evidence.

        The basis, raw modal coordinates and existing records are unchanged.
        Initially supports isolated fixed-frequency scalar/separable isotropic
        poles in lossless open stacks with an eligible matching chart. Raises
        RefinementFailed when support or numerical qualification is unavailable.
        Component indicators are empirical, not rigorous error bounds.
        """
        text = self._solver().refine_beta(int(mode_index), float(relative_tolerance),
            float(absolute_tolerance_rad_per_m),
            None if matching_z_m is None else float(matching_z_m), int(max_updates))
        return BetaRefinement.from_dict(json.loads(text))

    def beta_accuracy(self, mode_index: int, relative_tolerance: float = 0.01,
                      absolute_tolerance_rad_per_m: float = 0.0) -> BetaAccuracy:
        """Assess the numerical resolution of beta's real and imaginary parts.

        The retained source gauge and a derivative-confirmed native round-off
        floor are required. Missing evidence raises `AccuracyUnavailable`.
        The result is an empirical indicator, not a rigorous error bound.
        Raw mode values, field qualification and count completeness are unchanged.
        Use `quality.imaginary.require_value()` before attenuation calculations.
        The local analytic-domain convention is the same as for sensitivities.
        """
        text = self._solver().beta_accuracy(int(mode_index), float(relative_tolerance),
                                          float(absolute_tolerance_rad_per_m))
        return BetaAccuracy.from_dict(json.loads(text))

    def field_integrals(
        self,
        first_mode: int,
        second_mode: int | None = None,
        forms: Sequence[str | Mapping[str, Any]] = ("power_flux",),
    ) -> FieldIntegrals:
        """Closed-form integrals of quadratic forms of two unit-power modes of this
        basis over every region: left exterior, each layer, right exterior.

        `second_mode` defaults to `first_mode`. Each form is a name or a mapping:

        - "power_flux": (1/2) ∫ (E_b × H_a*) · x dz in W/m. Its real part summed
          over regions is the mode's signed power (±1) when a = b.
        - "cross": (1/2) ∫ (E_a × H_b) · x dz in W/m, unconjugated (the
          bilinear product of pole-residue normalisation).
        - "electric_energy": (1/4) ε0 ∫ E_a* · ε E_b dz in J/m².
        - "magnetic_energy": (1/4) μ0 ∫ H_a* · μ H_b dz in J/m².
        - {"form": "custom", "weight": W, "conjugate": bool}: ∫ f_a W f_b dz in
          V²/m on f = (Ex, Ey, Ez, Z0Hx, Z0Hy, Z0Hz), W a 6 × 6 complex array
          whose rows index the first mode, f_a conjugated when `conjugate`.

        Integrals are exact (not sampled). For nearly degenerate modes (weakly
        coupled guides) each mode's field is uncertain by about its root error
        over the splitting: unit power holds to 1e-11 or better at
        splitting/β above 2e-4, degrading to about 1e-8 at 5e-7; a pair too
        close to resolve leaves the basis incomplete. A side closed by a PML raises
        `UnsupportedTermination`; a malformed or non-finite weight `InvalidInput`.
        """
        second = first_mode if second_mode is None else second_mode
        text = self._solver().field_integrals(int(first_mode), int(second), _form_specs(forms))
        return FieldIntegrals.from_dict(json.loads(text))

    def local_coupling(self, parameter: Parameter, gap_rad_per_m: float | None = None) -> LocalCoupling:
        """The perturbation matrix and coupling coefficients of this basis along a
        fixed-wavelength `parameter`.

        The basis must be complete, its regions nonmagnetic with positive
        permittivity, and `parameter` neither the wavelength nor a permeability;
        otherwise `InvalidInput`. Modes whose propagation constants differ by no
        more than `gap_rad_per_m` (default 1e-6 k0) form an unresolved group
        whose mutual coefficients are absent.
        """
        gap = None if gap_rad_per_m is None else float(gap_rad_per_m)
        text = self._solver().local_coupling(_dumps(parameter.to_dict()), gap)
        return LocalCoupling.from_dict(json.loads(text))

    def project_field(
        self,
        field: Callable[[float, str], tuple[Any, Any]],
        support_m: tuple[float, float],
        interfaces_m: Sequence[float] = (),
        origin_m: float = 0.0,
        rank_rtol: float = 1e-8,
        field_id: str | None = None,
    ) -> FieldProjection:
        """Project a supplied field onto this complete basis.

        The modes are unit-power profiles and the pairing is the conjugated power
        overlap, the form that matches that normalisation (see
        `PowerNormalisation`).

        `field(z_m, side)` returns `(E, H)`: E in V/m and H in A/m, each three
        complex components (x, y, z), at position `z_m` in the field's own
        coordinate. `side` is "left" (the limit from -z), "right" (the limit from
        +z) or "interior". The field must vanish outside `support_m`;
        `interfaces_m` lists the points strictly inside the support where it may
        be discontinuous. `origin_m` places the basis's first interface in the
        field's coordinate.

        The callable runs once per distinct (position, side), from Python, inside
        an adaptive quadrature for each mode, so its cost sets the projection's.
        Each interval is integrated with uniform panels: a support far wider than
        the field's decay length costs samples and may exceed the sampling budget
        (`IntegrationFailed`). An exception the callable raises propagates
        unchanged; a wrong shape or a non-finite value raises `InvalidInput`.

        The result has the Gram matrix, the right-hand side, the numerical rank
        under `rank_rtol` and the singular values; at full rank, the coefficients,
        condition number and residual. `field_id` identifies the field in the
        record and so enters its hash; without it the field is unidentified.
        """
        lo, hi = support_m
        text = self._solver().project_field(
            _field_sampler(field),
            [float(lo), float(hi)],
            [float(z) for z in interfaces_m],
            float(origin_m),
            float(rank_rtol),
            None if field_id is None else str(field_id),
        )
        return FieldProjection.from_dict(json.loads(text))

    def project_tabulated(
        self,
        coordinates_m: Sequence[float] | np.ndarray,
        electric_v_per_m: Any,
        magnetic_a_per_m: Any,
        rule: str = "quadratic",
        origin_m: float = 0.0,
        rank_rtol: float = 1e-8,
        field_id: str | None = None,
    ) -> FieldProjection:
        """Project tabulated field data onto this complete basis.

        `rule` declares how the data reconstruct the field F:

        - "linear": linear between consecutive positions `coordinates_m`.
        - "quadratic": quadratic through consecutive triples; each run between
          repeated positions needs an even number of intervals.
        - "cell_average": constant over each cell; `coordinates_m` are the cell
          edges and E, H hold one average per cell.

        E (V/m) and H (A/m) have shape (n, 3). For a point rule, a position given
        twice holds the -z then the +z limit there. Every material interface
        inside the support must be such a repeated position (or a cell edge), or
        `InvalidInput` is raised: F is never reconstructed across a
        discontinuity. F vanishes outside the data. The reconstruction is
        integrated against each mode accurately, so its error is the declared
        reconstruction's alone (about h^2 for linear and cell averages, h^3 to h^4
        for quadratic). A stack with a PML side raises `InvalidInput`.

        The result is the record of `project_field`, with `interfaces_m` the
        data's break points and `reconstruction` naming the rule.
        """
        z = _positions(coordinates_m)
        arrays = []
        for name, values in (("electric_v_per_m", electric_v_per_m), ("magnetic_a_per_m", magnetic_a_per_m)):
            a = np.asarray(values, dtype=complex)
            if a.ndim != 2 or a.shape[1] != 3:
                raise InvalidInput(f"{name} must have shape (n, 3), got {a.shape}")
            arrays.append(np.ascontiguousarray(a.astype("<c16")).tobytes())
        text = self._solver().project_tabulated(
            str(rule),
            z.tolist(),
            arrays[0],
            arrays[1],
            float(origin_m),
            float(rank_rtol),
            None if field_id is None else str(field_id),
        )
        return FieldProjection.from_dict(json.loads(text))


@dataclass(frozen=True)
class PowerNormalisation:
    """How a profile was scaled to unit longitudinal power.

    Normalisation and pairing go together: unit-power guided profiles pair under
    the conjugated power overlap (`power_overlap`, `GuidedBasis.project_field`),
    and modal-basis modes, normalised to unit unconjugated self-pairing (the pole
    residue), pair under the unconjugated form (`ModalBasis.project_field`, the
    "cross" field integral). For a lossless guided mode the two norms differ by
    `bilinear_norm_w_per_m`, a recorded factor and phase.

    `phase_reference_component` names the left-interface field made real and
    positive: "Ey+Z0Hy", or "Ex+Z0Hx" where that vanishes. `bilinear_norm_w_per_m`
    is (1/2) ∫ (E × H) · x dz of the scaled fields, unconjugated, recorded for
    modes solved on the coupled channel; `seed_exterior_power_w_per_m` is
    recorded for the others.
    """

    signed_power_w_per_m: float
    scale: complex
    phase_reference: complex
    phase_reference_component: Literal["Ey+Z0Hy", "Ex+Z0Hx"]
    bilinear_norm_w_per_m: complex | None
    seed_power_w_per_m: float
    seed_exterior_power_w_per_m: tuple[float, float] | None

    def to_dict(self) -> dict[str, Any]:
        exterior = self.seed_exterior_power_w_per_m
        return {
            "signed_power_w_per_m": self.signed_power_w_per_m,
            "scale": _pair(self.scale),
            "phase_reference": _pair(self.phase_reference),
            "phase_reference_component": self.phase_reference_component,
            "bilinear_norm_w_per_m": _opt_pair(self.bilinear_norm_w_per_m),
            "seed_power_w_per_m": self.seed_power_w_per_m,
            "seed_exterior_power_w_per_m": None if exterior is None else list(exterior),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PowerNormalisation:
        exterior = d["seed_exterior_power_w_per_m"]
        return cls(
            d["signed_power_w_per_m"],
            _c(d["scale"]),
            _c(d["phase_reference"]),
            d["phase_reference_component"],
            _opt_c(d["bilinear_norm_w_per_m"]),
            d["seed_power_w_per_m"],
            None if exterior is None else tuple(exterior),
        )


def _components(re: Sequence[Sequence[float]], im: Sequence[Sequence[float]]) -> np.ndarray:
    a = np.asarray(re, dtype=float).reshape(-1, 3) + 1j * np.asarray(im, dtype=float).reshape(-1, 3)
    return _readonly(a)


@dataclass(frozen=True, eq=False)
class GuidedProfile(_Record):
    """Unit-power fields of one mode. Arrays have shape (n, 3): (x, y, z)."""

    conventions: Mapping[str, str]
    input_hash: str
    mode_index: int
    beta_rad_per_m: complex
    z_m: np.ndarray
    electric_v_per_m: np.ndarray
    magnetic_a_per_m: np.ndarray
    normalisation: PowerNormalisation
    relative_boundary_defect: float | None
    interface_side: str = "+z"
    _kind = "guided_profile"

    def to_dict(self) -> dict[str, Any]:
        e, h = self.electric_v_per_m, self.magnetic_a_per_m
        return {
            "schema": "lamina.guided_profile",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "input_hash": self.input_hash,
            "mode_index": self.mode_index,
            "beta_rad_per_m": _pair(self.beta_rad_per_m),
            "z_m": self.z_m.tolist(),
            "electric_real": e.real.tolist(),
            "electric_imag": e.imag.tolist(),
            "magnetic_real": h.real.tolist(),
            "magnetic_imag": h.imag.tolist(),
            "normalisation": self.normalisation.to_dict(),
            "relative_boundary_defect": self.relative_boundary_defect,
            **({"interface_side": "-z"} if self.interface_side == "-z" else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuidedProfile:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["input_hash"],
            d["mode_index"],
            _c(d["beta_rad_per_m"]),
            _readonly(np.asarray(d["z_m"], dtype=float)),
            _components(d["electric_real"], d["electric_imag"]),
            _components(d["magnetic_real"], d["magnetic_imag"]),
            PowerNormalisation.from_dict(d["normalisation"]),
            d["relative_boundary_defect"],
            d.get("interface_side", "+z"),
        )


@dataclass(frozen=True)
class Partial:
    """One characteristic partial, or the reason it is unavailable."""

    parameter: Literal["k0", "beta", "thickness"]
    layer: int | None
    value: complex | None
    unit: str
    held_fixed: str | None
    failure: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameter": self.parameter,
            "layer": self.layer,
            "value": _opt_pair(self.value),
            "unit": self.unit,
            "held_fixed": self.held_fixed,
            "failure": self.failure,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Partial:
        return cls(d["parameter"], d["layer"], _opt_c(d["value"]), d["unit"], d["held_fixed"], d["failure"])


@dataclass(frozen=True)
class Slope:
    """One implicit simple-root slope, or the reason it is unavailable."""

    name: Literal["dbeta_dk0", "dbeta_dthickness"]
    layer: int | None
    value: complex | None
    unit: str
    failure: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "layer": self.layer,
            "value": _opt_pair(self.value),
            "unit": self.unit,
            "failure": self.failure,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Slope:
        return cls(d["name"], d["layer"], _opt_c(d["value"]), d["unit"], d["failure"])


@dataclass(frozen=True, eq=False)
class LocalDerivatives(_Record):
    """Local derivatives at one accepted root.

    The characteristic and its partials are in lamina-core's backend gauge;
    the implicit slopes are gauge free. These are complex local slopes, not a
    certified group velocity.
    """

    conventions: Mapping[str, str]
    assumption: str
    input_hash: str
    mode_index: int
    characteristic: complex | None
    characteristic_failure: str | None
    partials: tuple[Partial, ...]
    slopes: tuple[Slope, ...]
    _kind = "local_derivatives"

    @property
    def dbeta_dk0(self) -> complex | None:
        return next(s.value for s in self.slopes if s.name == "dbeta_dk0")

    def dbeta_dthickness(self, layer: int) -> complex | None:
        """d beta / d(thickness of `layer`), in rad/m per m."""
        for s in self.slopes:
            if s.name == "dbeta_dthickness" and s.layer == layer:
                return s.value
        raise KeyError(f"layer {layer} was not requested")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lamina.local_derivatives",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "mode_index": self.mode_index,
            "characteristic": _opt_pair(self.characteristic),
            "characteristic_failure": self.characteristic_failure,
            "partials": [p.to_dict() for p in self.partials],
            "slopes": [s.to_dict() for s in self.slopes],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LocalDerivatives:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["input_hash"],
            d["mode_index"],
            _opt_c(d["characteristic"]),
            d["characteristic_failure"],
            tuple(Partial.from_dict(p) for p in d["partials"]),
            tuple(Slope.from_dict(s) for s in d["slopes"]),
        )


@dataclass(frozen=True)
class Parameter:
    """A stack or material parameter to differentiate with respect to.

    Regions run left exterior (0), layers (1..n), right exterior (n + 1).
    Interfaces run 0..n from the left. Build one with the class methods.
    Parameters whose stack-frame rate is off-diagonal or complex (tensor
    components off the diagonal, rotations), and every parameter of a mode
    counted by the argument principle, give dβ only: request no `z_m`.
    """

    kind: str
    layer: int | None = None
    interface: int | None = None
    region: int | None = None
    term: int | None = None
    component: tuple[int, int] | None = None
    axis: str | None = None

    def __post_init__(self) -> None:
        if self.component is not None:
            row, column = self.component
            object.__setattr__(self, "component", (int(row), int(column)))

    @classmethod
    def thickness(cls, layer: int) -> Parameter:
        """A layer's thickness, with the interfaces to its left fixed (per m)."""
        return cls("thickness", layer=layer)

    @classmethod
    def interface_position(cls, interface: int) -> Parameter:
        """One interface's position, with its neighbours fixed (per m)."""
        return cls("interface", interface=interface)

    @classmethod
    def translation(cls) -> Parameter:
        """A rigid translation of the whole stack along z (per m)."""
        return cls("translation")

    @classmethod
    def wavelength(cls) -> Parameter:
        """The vacuum wavelength, with every material's dispersion (per m)."""
        return cls("wavelength")

    @classmethod
    def permittivity(cls, region: int, component: tuple[int, int] | None = None) -> Parameter:
        """A region's relative permittivity at the operating wavelength (per unit):
        the stack-frame entry `component = (row, column)` (0, 1, 2 for x, y, z), or
        with no component every diagonal entry at once."""
        return cls("permittivity", region=region, component=component)

    @classmethod
    def permeability(cls, region: int, component: tuple[int, int] | None = None) -> Parameter:
        """A region's relative permeability, as `permittivity`."""
        return cls("permeability", region=region, component=component)

    @classmethod
    def rotation(cls, region: int, axis: Literal["x", "y", "z"]) -> Parameter:
        """A turn of a region's material about a stack axis (per radian):
        dT/dθ = G T − T G for ε and μ, with G v = axis × v."""
        return cls("rotation", region=region, axis=axis)

    @classmethod
    def sellmeier_constant(cls, region: int, axis: str | None = None) -> Parameter:
        """The Sellmeier constant of a region's model; `axis` names the model of
        a tensor region ("x", "y", "z" of a `Diagonal`, "a", "b", "c" of a
        principal medium; a uniaxial medium's ordinary model sits on a and b)."""
        return cls("sellmeier_constant", region=region, axis=axis)

    @classmethod
    def sellmeier_coefficient(cls, region: int, term: int, axis: str | None = None) -> Parameter:
        return cls("sellmeier_coefficient", region=region, term=term, axis=axis)

    @classmethod
    def sellmeier_pole_wavelength(cls, region: int, term: int, axis: str | None = None) -> Parameter:
        """A Sellmeier pole wavelength (per m)."""
        return cls("sellmeier_pole_wavelength", region=region, term=term, axis=axis)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        for key in ("layer", "interface", "region", "term"):
            value = getattr(self, key)
            if value is not None:
                d[key] = int(value)
        if self.kind in ("permittivity", "permeability"):
            d["component"] = None if self.component is None else list(self.component)
        if self.kind == "rotation" or self.kind.startswith("sellmeier_"):
            d["axis"] = self.axis
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Parameter:
        d = dict(d)
        if d.get("component") is not None:
            d["component"] = tuple(d["component"])
        return cls(**d)


@dataclass(frozen=True)
class Conditioning:
    """Conditioning of the implicit derivative at a simple root."""

    characteristic: complex
    characteristic_direction: complex
    characteristic_beta: complex
    denominator_threshold: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "characteristic": _pair(self.characteristic),
            "characteristic_direction": _pair(self.characteristic_direction),
            "characteristic_beta": _pair(self.characteristic_beta),
            "denominator_threshold": self.denominator_threshold,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Conditioning:
        return cls(
            _c(d["characteristic"]),
            _c(d["characteristic_direction"]),
            _c(d["characteristic_beta"]),
            d["denominator_threshold"],
        )


@dataclass(frozen=True, eq=False)
class GuidedSensitivity(_Record):
    """Total derivatives of one mode with respect to one parameter.

    `dbeta_rad_per_m` is in rad/m per `parameter_unit`. Field arrays have shape
    (n, 3); derivative arrays are per `parameter_unit` and are zero where
    `sample_failures` names a cause. Fractions run left exterior, layers, right
    exterior; they sum to one and their rates to zero. Modes solved on the
    coupled channel carry dβ/dp only: no samples and no fractions (None).
    """

    conventions: Mapping[str, str]
    assumption: str
    input_hash: str
    mode_index: int
    parameter: Parameter
    parameter_unit: str
    frame: str
    beta_rad_per_m: complex
    dbeta_rad_per_m: complex
    conditioning: Conditioning
    z_m: np.ndarray
    electric_v_per_m: np.ndarray
    magnetic_a_per_m: np.ndarray
    d_electric_v_per_m: np.ndarray
    d_magnetic_a_per_m: np.ndarray
    sample_failures: tuple[str | None, ...]
    power_fractions: np.ndarray | None
    power_fraction_rates: np.ndarray | None
    _kind = "guided_sensitivity"

    def to_dict(self) -> dict[str, Any]:
        e, h = self.electric_v_per_m, self.magnetic_a_per_m
        de, dh = self.d_electric_v_per_m, self.d_magnetic_a_per_m
        return {
            "schema": "lamina.guided_sensitivity",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "mode_index": self.mode_index,
            "parameter": self.parameter.to_dict(),
            "parameter_unit": self.parameter_unit,
            "frame": self.frame,
            "beta_rad_per_m": _pair(self.beta_rad_per_m),
            "dbeta_rad_per_m": _pair(self.dbeta_rad_per_m),
            "conditioning": self.conditioning.to_dict(),
            "z_m": self.z_m.tolist(),
            "electric_real": e.real.tolist(),
            "electric_imag": e.imag.tolist(),
            "magnetic_real": h.real.tolist(),
            "magnetic_imag": h.imag.tolist(),
            "d_electric_real": de.real.tolist(),
            "d_electric_imag": de.imag.tolist(),
            "d_magnetic_real": dh.real.tolist(),
            "d_magnetic_imag": dh.imag.tolist(),
            "sample_failures": list(self.sample_failures),
            "power_fractions": _opt_list(self.power_fractions),
            "power_fraction_rates": _opt_list(self.power_fraction_rates),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GuidedSensitivity:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["input_hash"],
            d["mode_index"],
            Parameter.from_dict(d["parameter"]),
            d["parameter_unit"],
            d["frame"],
            _c(d["beta_rad_per_m"]),
            _c(d["dbeta_rad_per_m"]),
            Conditioning.from_dict(d["conditioning"]),
            _readonly(np.asarray(d["z_m"], dtype=float)),
            _components(d["electric_real"], d["electric_imag"]),
            _components(d["magnetic_real"], d["magnetic_imag"]),
            _components(d["d_electric_real"], d["d_electric_imag"]),
            _components(d["d_magnetic_real"], d["d_magnetic_imag"]),
            tuple(d["sample_failures"]),
            _opt_array(d["power_fractions"]),
            _opt_array(d["power_fraction_rates"]),
        )


@dataclass(frozen=True, eq=False)
class GroupIndex(_Record):
    """A certified group index: `value` = Re(dβ/dk0), signed like β, agreeing with
    the energy-velocity estimate c W / P within `tolerance`."""

    conventions: Mapping[str, str]
    assumption: str
    input_hash: str
    mode_index: int
    value: float
    derivative: complex
    energy_estimate: float
    relative_discrepancy: float
    tolerance: float
    conditioning: Conditioning
    _kind = "group_index"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lamina.group_index",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "mode_index": self.mode_index,
            "value": self.value,
            "derivative": _pair(self.derivative),
            "energy_estimate": self.energy_estimate,
            "relative_discrepancy": self.relative_discrepancy,
            "tolerance": self.tolerance,
            "conditioning": self.conditioning.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GroupIndex:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["input_hash"],
            d["mode_index"],
            d["value"],
            _c(d["derivative"]),
            d["energy_estimate"],
            d["relative_discrepancy"],
            d["tolerance"],
            Conditioning.from_dict(d["conditioning"]),
        )


@dataclass(frozen=True)
class AccuracyComponent:
    """Signed beta component and an empirical indicator, all in rad/m.

    `estimated_resolved` means the indicator meets the requested tolerance;
    it is not a rigorous error bound or a physical accuracy certificate.
    """
    value_rad_per_m: float
    absolute_error_indicator_rad_per_m: float
    relative_error_indicator: float | None
    requested_tolerance_rad_per_m: float
    status: Literal["estimated_resolved", "unresolved"]

    def require_value(self) -> float:
        """Return the signed component only when its assessment passes."""
        values = (self.value_rad_per_m, self.absolute_error_indicator_rad_per_m,
                  self.requested_tolerance_rad_per_m)
        if (not all(math.isfinite(v) for v in values)
            or self.absolute_error_indicator_rad_per_m < 0
            or self.requested_tolerance_rad_per_m < 0
            or self.status != "estimated_resolved"
            or self.absolute_error_indicator_rad_per_m > self.requested_tolerance_rad_per_m):
            raise AccuracyUnavailable("beta component accuracy is unresolved or unavailable")
        return self.value_rad_per_m

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in (
            "value_rad_per_m", "absolute_error_indicator_rad_per_m",
            "relative_error_indicator", "requested_tolerance_rad_per_m", "status")}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AccuracyComponent:
        return cls(**{name: d[name] for name in (
            "value_rad_per_m", "absolute_error_indicator_rad_per_m",
            "relative_error_indicator", "requested_tolerance_rad_per_m", "status")})


@dataclass(frozen=True)
class BetaAccuracyEvidence:
    native_coordinate: complex
    native_characteristic: complex
    native_derivative: complex
    native_residual_floor: float
    physical_characteristic: complex
    physical_beta_derivative_per_rad_per_m: complex
    physical_newton_correction_rad_per_m: complex
    mapped_roundoff_indicator_rad_per_m: float
    indicator_is_bound: bool

    def to_dict(self) -> dict[str, Any]:
        return {name: _pair(getattr(self, name)) if name in (
            "native_coordinate", "native_characteristic", "native_derivative",
            "physical_characteristic", "physical_beta_derivative_per_rad_per_m",
            "physical_newton_correction_rad_per_m") else getattr(self, name)
            for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaAccuracyEvidence:
        return cls(**{name: _c(d[name]) if name in (
            "native_coordinate", "native_characteristic", "native_derivative",
            "physical_characteristic", "physical_beta_derivative_per_rad_per_m",
            "physical_newton_correction_rad_per_m") else d[name]
            for name in cls.__dataclass_fields__})


@dataclass(frozen=True, eq=False)
class BetaAccuracy(_Record):
    """Owned fixed-frequency beta assessment; independent of basis completeness."""
    conventions: Mapping[str, str]
    assumption: str
    input_hash: str
    mode_index: int
    source_backend: str
    relative_tolerance: float
    absolute_tolerance_rad_per_m: float
    real: AccuracyComponent
    imaginary: AccuracyComponent
    evidence: BetaAccuracyEvidence
    _kind = "beta_accuracy"

    @property
    def beta_rad_per_m(self) -> complex:
        return complex(self.real.value_rad_per_m, self.imaginary.value_rad_per_m)

    def to_dict(self) -> dict[str, Any]:
        return dict(schema="lamina.beta_accuracy", schema_version=1,
            conventions=dict(self.conventions), assumption=self.assumption,
            input_hash=self.input_hash, mode_index=self.mode_index, source_backend=self.source_backend,
            relative_tolerance=self.relative_tolerance, absolute_tolerance_rad_per_m=self.absolute_tolerance_rad_per_m,
            real=self.real.to_dict(), imaginary=self.imaginary.to_dict(), evidence=self.evidence.to_dict())

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaAccuracy:
        return cls(MappingProxyType(dict(d["conventions"])), d["assumption"], d["input_hash"],
            d["mode_index"], d["source_backend"], d["relative_tolerance"], d["absolute_tolerance_rad_per_m"],
            AccuracyComponent.from_dict(d["real"]), AccuracyComponent.from_dict(d["imaginary"]),
            BetaAccuracyEvidence.from_dict(d["evidence"]))


@dataclass(frozen=True)
class BetaRefinementSource:
    native_units: str
    native_coordinate: complex
    native_characteristic: complex
    native_derivative: complex
    native_residual_floor: float | None
    native_enclosure: tuple[float, float, float, float]
    exterior_roots_rad_per_m: tuple[complex, complex]

    def to_dict(self) -> dict[str, Any]:
        return dict(native_units=self.native_units, native_coordinate=_pair(self.native_coordinate),
            native_characteristic=_pair(self.native_characteristic), native_derivative=_pair(self.native_derivative),
            native_residual_floor=self.native_residual_floor, native_enclosure=list(self.native_enclosure),
            exterior_roots_rad_per_m=[_pair(v) for v in self.exterior_roots_rad_per_m])

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaRefinementSource:
        return cls(d["native_units"], _c(d["native_coordinate"]), _c(d["native_characteristic"]),
            _c(d["native_derivative"]), d["native_residual_floor"], tuple(d["native_enclosure"]),
            tuple(_c(v) for v in d["exterior_roots_rad_per_m"]))


@dataclass(frozen=True)
class BetaRefinementRun:
    matching_z_m: float
    beta_rad_per_m: complex
    residual_per_m: complex
    beta_derivative: complex
    last_correction_rad_per_m: complex
    denominator_condition: float
    updates: int
    evaluations: int

    def to_dict(self) -> dict[str, Any]:
        return {name: _pair(getattr(self, name)) if name in (
            "beta_rad_per_m", "residual_per_m", "beta_derivative", "last_correction_rad_per_m")
            else getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaRefinementRun:
        return cls(**{name: _c(d[name]) if name in (
            "beta_rad_per_m", "residual_per_m", "beta_derivative", "last_correction_rad_per_m")
            else d[name] for name in cls.__dataclass_fields__})


@dataclass(frozen=True, eq=False)
class BetaRefinement(_Record):
    """Owned physical coordinate and evidence; does not modify its source basis."""
    conventions: Mapping[str, str]
    assumption: str
    local_assumption: str
    input_hash: str
    mode_index: int
    source_backend: str
    source_channel: str
    polarisation: str
    characteristic: str
    real_axis_enforced: bool
    channel_evaluations: int
    indicator_is_bound: bool
    original_beta_rad_per_m: complex
    beta_rad_per_m: complex
    k0_rad_per_m: float
    relative_tolerance: float
    absolute_tolerance_rad_per_m: float
    max_updates: int
    real: AccuracyComponent
    imaginary: AccuracyComponent
    source: BetaRefinementSource
    runs: tuple[BetaRefinementRun, BetaRefinementRun]
    _kind = "physical_beta_refinement"

    @property
    def n_eff(self) -> complex:
        return self.beta_rad_per_m / self.k0_rad_per_m

    @property
    def original_n_eff(self) -> complex:
        return self.original_beta_rad_per_m / self.k0_rad_per_m

    @property
    def matching_evaluations(self) -> int:
        return self.channel_evaluations + sum(r.evaluations for r in self.runs)

    def to_dict(self) -> dict[str, Any]:
        d = {name: getattr(self, name) for name in self.__dataclass_fields__}
        d.update(schema="lamina.physical_beta_refinement", schema_version=1,
            conventions=dict(self.conventions), original_beta_rad_per_m=_pair(self.original_beta_rad_per_m),
            beta_rad_per_m=_pair(self.beta_rad_per_m), real=self.real.to_dict(), imaginary=self.imaginary.to_dict(),
            source=self.source.to_dict(), runs=[r.to_dict() for r in self.runs])
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaRefinement:
        values = {name: d[name] for name in cls.__dataclass_fields__}
        values.update(conventions=MappingProxyType(dict(d["conventions"])),
            original_beta_rad_per_m=_c(d["original_beta_rad_per_m"]), beta_rad_per_m=_c(d["beta_rad_per_m"]),
            real=AccuracyComponent.from_dict(d["real"]), imaginary=AccuracyComponent.from_dict(d["imaginary"]),
            source=BetaRefinementSource.from_dict(d["source"]), runs=tuple(BetaRefinementRun.from_dict(r) for r in d["runs"]))
        return cls(**values)


# ---------------------------------------------------------------- pairings


def _origins(origins_m: tuple[float, float]) -> list[float]:
    first, second = origins_m
    return [float(first), float(second)]


def _positions(z_m: Sequence[float] | np.ndarray) -> np.ndarray:
    """One-dimensional finite float64 positions."""
    z = np.asarray(z_m, dtype=float)
    if z.ndim != 1:
        raise InvalidInput(f"z_m must be one-dimensional, got shape {z.shape}")
    if not np.all(np.isfinite(z)):
        raise InvalidInput("z_m must be finite")
    return np.ascontiguousarray(z)


def _field_arrays(native: Any, z_m: Any, modes: Sequence[Any], side: str) -> tuple[np.ndarray, np.ndarray]:
    z = _positions(z_m)
    indices = [int(getattr(m, "index", m)) for m in modes]
    e, h = native.field_arrays(indices, z.astype("<f8").tobytes(), side)
    shape = (len(indices), len(z), 3)
    out = tuple(np.frombuffer(b, dtype="<c16").reshape(shape) for b in (e, h))
    return out[0], out[1]


def _form_specs(forms: Sequence[str | Mapping[str, Any]]) -> str:
    """Serialise field-integral forms: names, or mappings with a 6 x 6 custom weight."""
    specs = []
    for f in forms:
        if isinstance(f, str):
            specs.append({"form": f})
            continue
        spec = dict(f)
        if spec.get("form") == "custom":
            w = np.asarray(spec["weight"], dtype=complex)
            if w.shape != (6, 6):
                raise InvalidInput(f"custom weight must be 6 x 6, got {w.shape}")
            spec["weight"] = [[[float(z.real), float(z.imag)] for z in row] for row in w]
            spec["conjugate"] = bool(spec.get("conjugate", True))
        specs.append(spec)
    return _dumps(specs)

@dataclass(frozen=True, eq=False)
class FieldIntegrals(_Record):
    """Closed-form region integrals of quadratic forms of two unit-power modes.

    `values` is a complex array of shape (n_forms, n_regions), regions ordered
    left exterior, layers left to right, right exterior. `boundaries_m` are the
    interface positions, the first interface at 0. See
    `GuidedBasis.field_integrals` for each form's definition and units.
    """

    conventions: Mapping[str, str]
    assumption: str
    input_hash: str
    first_mode_index: int
    second_mode_index: int
    forms: tuple[Mapping[str, Any], ...]
    values: np.ndarray
    boundaries_m: np.ndarray
    _kind = "field_integrals"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lamina.field_integrals",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "first_mode_index": self.first_mode_index,
            "second_mode_index": self.second_mode_index,
            "forms": [dict(f) for f in self.forms],
            "values": [[_pair(z) for z in row] for row in self.values],
            "boundaries_m": [float(z) for z in self.boundaries_m],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FieldIntegrals:
        values = np.array([[_c(z) for z in row] for row in d["values"]], dtype=complex)
        values.setflags(write=False)
        boundaries = np.array(d["boundaries_m"], dtype=float)
        boundaries.setflags(write=False)
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["input_hash"],
            d["first_mode_index"],
            d["second_mode_index"],
            tuple(MappingProxyType(dict(f)) for f in d["forms"]),
            values,
            boundaries,
        )

def _complex_matrix(re: Sequence[Sequence[float]], im: Sequence[Sequence[float]]) -> np.ndarray:
    return _readonly(np.asarray(re, dtype=float) + 1j * np.asarray(im, dtype=float))


def _complex_vector(re: Sequence[float], im: Sequence[float]) -> np.ndarray:
    return _readonly(np.asarray(re, dtype=float) + 1j * np.asarray(im, dtype=float))


def _optional_matrix(rows: Sequence[Sequence[float | None]]) -> np.ndarray:
    return np.array([[math.nan if v is None else v for v in row] for row in rows], dtype=float)


def _optional_rows(a: np.ndarray, present: np.ndarray) -> list[list[float | None]]:
    return [
        [float(v) if ok else None for v, ok in zip(row, mask)]
        for row, mask in zip(a.tolist(), present.tolist())
    ]


class _TwoModeRecord(_Record):
    """Fields shared by the records of two registered modes."""

    def _identity(self, schema: str) -> dict[str, Any]:
        return {
            "schema": schema,
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),  # type: ignore[attr-defined]
            "assumption": self.assumption,  # type: ignore[attr-defined]
            "definition": self.definition,  # type: ignore[attr-defined]
            "first_input_hash": self.first_input_hash,  # type: ignore[attr-defined]
            "first_mode_index": self.first_mode_index,  # type: ignore[attr-defined]
            "second_input_hash": self.second_input_hash,  # type: ignore[attr-defined]
            "second_mode_index": self.second_mode_index,  # type: ignore[attr-defined]
        }


@dataclass(frozen=True, eq=False)
class PowerOverlap(_TwoModeRecord):
    """The power pairing (1/4) ∫ (E1 × H2* + E2* × H1) · x dz of two unit-power
    modes, linear in the first, in W/m.

    `origins_m` places each basis's first interface in a common frame.
    `exterior_power_w_per_m` holds the analytic tails beyond the outermost
    interfaces (left, right); `partition_m` is the union of both stacks'
    interfaces; `quadrature_change_w_per_m` is the change between the last two
    composite estimates.
    """

    conventions: Mapping[str, str]
    assumption: str
    definition: str
    first_input_hash: str
    first_mode_index: int
    second_input_hash: str
    second_mode_index: int
    origins_m: tuple[float, float]
    power_w_per_m: complex
    exterior_power_w_per_m: tuple[complex, complex]
    partition_m: np.ndarray
    sample_count: int
    quadrature_change_w_per_m: float
    _kind = "guided_power_overlap"

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._identity("lamina.guided_power_overlap"),
            "origins_m": list(self.origins_m),
            "power_w_per_m": _pair(self.power_w_per_m),
            "exterior_power_w_per_m": [_pair(z) for z in self.exterior_power_w_per_m],
            "partition_m": self.partition_m.tolist(),
            "sample_count": self.sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PowerOverlap:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["definition"],
            d["first_input_hash"],
            d["first_mode_index"],
            d["second_input_hash"],
            d["second_mode_index"],
            tuple(d["origins_m"]),
            _c(d["power_w_per_m"]),
            tuple(_c(z) for z in d["exterior_power_w_per_m"]),
            _readonly(np.asarray(d["partition_m"], dtype=float)),
            d["sample_count"],
            d["quadrature_change_w_per_m"],
        )


@dataclass(frozen=True, eq=False)
class PowerOverlapSensitivity(_TwoModeRecord):
    """The power overlap of two modes and its derivative, each stack along its own
    parameter (None holds it fixed), per one shared `parameter_unit`.

    The base overlap and its evidence are always present. `power_rate_w_per_m`
    is in W/m per `parameter_unit`; when the derivative cannot be formed it is
    None and `derivative_failure` names the cause.
    """

    conventions: Mapping[str, str]
    assumption: str
    definition: str
    first_input_hash: str
    first_mode_index: int
    second_input_hash: str
    second_mode_index: int
    first_parameter: Parameter | None
    second_parameter: Parameter | None
    parameter_unit: str
    origins_m: tuple[float, float]
    power_w_per_m: complex
    exterior_power_w_per_m: tuple[complex, complex]
    partition_m: np.ndarray
    sample_count: int
    quadrature_change_w_per_m: float
    power_rate_w_per_m: complex | None
    exterior_rates_w_per_m: tuple[complex, complex] | None
    rate_sample_count: int | None
    rate_quadrature_change_w_per_m: float | None
    derivative_failure: str | None
    _kind = "guided_overlap_sensitivity"

    def to_dict(self) -> dict[str, Any]:
        rates = self.exterior_rates_w_per_m
        return {
            **self._identity("lamina.guided_overlap_sensitivity"),
            "first_parameter": None if self.first_parameter is None else self.first_parameter.to_dict(),
            "second_parameter": None if self.second_parameter is None else self.second_parameter.to_dict(),
            "parameter_unit": self.parameter_unit,
            "origins_m": list(self.origins_m),
            "power_w_per_m": _pair(self.power_w_per_m),
            "exterior_power_w_per_m": [_pair(z) for z in self.exterior_power_w_per_m],
            "partition_m": self.partition_m.tolist(),
            "sample_count": self.sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
            "power_rate_w_per_m": _opt_pair(self.power_rate_w_per_m),
            "exterior_rates_w_per_m": None if rates is None else [_pair(z) for z in rates],
            "rate_sample_count": self.rate_sample_count,
            "rate_quadrature_change_w_per_m": self.rate_quadrature_change_w_per_m,
            "derivative_failure": self.derivative_failure,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> PowerOverlapSensitivity:
        def parameter(p: Mapping[str, Any] | None) -> Parameter | None:
            return None if p is None else Parameter.from_dict(p)

        rates = d["exterior_rates_w_per_m"]
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["definition"],
            d["first_input_hash"],
            d["first_mode_index"],
            d["second_input_hash"],
            d["second_mode_index"],
            parameter(d["first_parameter"]),
            parameter(d["second_parameter"]),
            d["parameter_unit"],
            tuple(d["origins_m"]),
            _c(d["power_w_per_m"]),
            tuple(_c(z) for z in d["exterior_power_w_per_m"]),
            _readonly(np.asarray(d["partition_m"], dtype=float)),
            d["sample_count"],
            d["quadrature_change_w_per_m"],
            _opt_c(d["power_rate_w_per_m"]),
            None if rates is None else tuple(_c(z) for z in rates),
            d["rate_sample_count"],
            d["rate_quadrature_change_w_per_m"],
            d["derivative_failure"],
        )


@dataclass(frozen=True, eq=False)
class Reciprocity(_TwoModeRecord):
    """The unconjugated, antisymmetric flux ∫ (E1 × H2 − E2 × H1) · x dz of two
    unit-power modes, in W/m, registered as for `PowerOverlap`."""

    conventions: Mapping[str, str]
    assumption: str
    definition: str
    first_input_hash: str
    first_mode_index: int
    second_input_hash: str
    second_mode_index: int
    origins_m: tuple[float, float]
    flux_w_per_m: complex
    exterior_flux_w_per_m: tuple[complex, complex]
    partition_m: np.ndarray
    sample_count: int
    quadrature_change_w_per_m: float
    _kind = "guided_reciprocity"

    def to_dict(self) -> dict[str, Any]:
        return {
            **self._identity("lamina.guided_reciprocity"),
            "origins_m": list(self.origins_m),
            "flux_w_per_m": _pair(self.flux_w_per_m),
            "exterior_flux_w_per_m": [_pair(z) for z in self.exterior_flux_w_per_m],
            "partition_m": self.partition_m.tolist(),
            "sample_count": self.sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Reciprocity:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["definition"],
            d["first_input_hash"],
            d["first_mode_index"],
            d["second_input_hash"],
            d["second_mode_index"],
            tuple(d["origins_m"]),
            _c(d["flux_w_per_m"]),
            tuple(_c(z) for z in d["exterior_flux_w_per_m"]),
            _readonly(np.asarray(d["partition_m"], dtype=float)),
            d["sample_count"],
            d["quadrature_change_w_per_m"],
        )


@dataclass(frozen=True, eq=False)
class LocalCoupling(_Record):
    """The local coupling of a basis along one fixed-wavelength parameter.

    `perturbation_matrix_rad_per_m` is Hermitian, in rad/m per `parameter_unit`;
    on a forward basis its diagonal is each mode's dβ/dp. `coefficients` are per
    `parameter_unit`, row the receiving mode and column the differentiated mode;
    entries on the diagonal and within an unresolved group are absent: nan there,
    with `coefficient_resolved` False. `unresolved_groups` lists the modes whose
    propagation constants lie within `gap_rad_per_m` of each other.
    """

    conventions: Mapping[str, str]
    assumption: str
    definition: str
    input_hash: str
    parameter: Parameter
    parameter_unit: str
    gap_rad_per_m: float
    perturbation_matrix_rad_per_m: np.ndarray
    coefficients: np.ndarray
    coefficient_resolved: np.ndarray
    unresolved_groups: tuple[tuple[int, ...], ...]
    quadrature_change_rad_per_m: float
    _kind = "guided_local_coupling"

    def to_dict(self) -> dict[str, Any]:
        m, c, ok = self.perturbation_matrix_rad_per_m, self.coefficients, self.coefficient_resolved
        return {
            "schema": "lamina.guided_local_coupling",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "definition": self.definition,
            "input_hash": self.input_hash,
            "parameter": self.parameter.to_dict(),
            "parameter_unit": self.parameter_unit,
            "gap_rad_per_m": self.gap_rad_per_m,
            "perturbation_matrix_real": m.real.tolist(),
            "perturbation_matrix_imag": m.imag.tolist(),
            "coefficients_real": _optional_rows(c.real, ok),
            "coefficients_imag": _optional_rows(c.imag, ok),
            "unresolved_groups": [list(g) for g in self.unresolved_groups],
            "quadrature_change_rad_per_m": self.quadrature_change_rad_per_m,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LocalCoupling:
        re = _optional_matrix(d["coefficients_real"])
        im = _optional_matrix(d["coefficients_imag"])
        resolved = np.array(
            [[v is not None for v in row] for row in d["coefficients_real"]], dtype=bool
        ).reshape(re.shape)
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["definition"],
            d["input_hash"],
            Parameter.from_dict(d["parameter"]),
            d["parameter_unit"],
            d["gap_rad_per_m"],
            _complex_matrix(d["perturbation_matrix_real"], d["perturbation_matrix_imag"]),
            _readonly(re + 1j * im),
            _readonly(resolved),
            tuple(tuple(g) for g in d["unresolved_groups"]),
            d["quadrature_change_rad_per_m"],
        )


@dataclass(frozen=True, eq=False)
class FieldProjection(_Record):
    """The projection of a supplied field onto a complete basis.

    Solves G c = b, with `gram_w_per_m[i, j]` the power overlap of mode j with
    mode i and `right_hand_side_w_per_m[i]` that of the supplied field with
    mode i over the support. `rank` counts the singular values above
    `rank_rtol` times the largest. Below full rank, `coefficients`,
    `condition_number` and `residual_w_per_m` are None.
    `field_sample_count` is the number of distinct samples of the field.
    """

    conventions: Mapping[str, str]
    assumption: str
    definition: str
    input_hash: str
    field_id: str | None
    support_m: tuple[float, float]
    interfaces_m: tuple[float, ...]
    origin_m: float
    rank_rtol: float
    gram_w_per_m: np.ndarray
    right_hand_side_w_per_m: np.ndarray
    rank: int
    singular_values_w_per_m: np.ndarray
    field_sample_count: int
    quadrature_change_w_per_m: float
    coefficients: np.ndarray | None
    condition_number: float | None
    residual_w_per_m: float | None
    reconstruction: str | None = None
    _kind = "guided_projection"

    @property
    def is_full_rank(self) -> bool:
        return self.coefficients is not None

    def to_dict(self) -> dict[str, Any]:
        g, b, c = self.gram_w_per_m, self.right_hand_side_w_per_m, self.coefficients
        return {
            "schema": "lamina.guided_projection",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "assumption": self.assumption,
            "definition": self.definition,
            "input_hash": self.input_hash,
            "field_id": self.field_id,
            "support_m": list(self.support_m),
            "interfaces_m": list(self.interfaces_m),
            "origin_m": self.origin_m,
            "rank_rtol": self.rank_rtol,
            "gram_real": g.real.tolist(),
            "gram_imag": g.imag.tolist(),
            "right_hand_side_real": b.real.tolist(),
            "right_hand_side_imag": b.imag.tolist(),
            "rank": self.rank,
            "singular_values_w_per_m": self.singular_values_w_per_m.tolist(),
            "field_sample_count": self.field_sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
            "coefficients_real": None if c is None else c.real.tolist(),
            "coefficients_imag": None if c is None else c.imag.tolist(),
            "condition_number": self.condition_number,
            "residual_w_per_m": self.residual_w_per_m,
            **({} if self.reconstruction is None else {"reconstruction": self.reconstruction}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FieldProjection:
        c_re, c_im = d["coefficients_real"], d["coefficients_imag"]
        coefficients = None if c_re is None or c_im is None else _complex_vector(c_re, c_im)
        return cls(
            MappingProxyType(dict(d["conventions"])),
            d["assumption"],
            d["definition"],
            d["input_hash"],
            d["field_id"],
            tuple(d["support_m"]),
            tuple(d["interfaces_m"]),
            d["origin_m"],
            d["rank_rtol"],
            _complex_matrix(d["gram_real"], d["gram_imag"]),
            _complex_vector(d["right_hand_side_real"], d["right_hand_side_imag"]),
            d["rank"],
            _readonly(np.asarray(d["singular_values_w_per_m"], dtype=float)),
            d["field_sample_count"],
            d["quadrature_change_w_per_m"],
            coefficients,
            d["condition_number"],
            d["residual_w_per_m"],
            d.get("reconstruction"),
        )


def _field_sampler(field: Callable[[float, str], tuple[Any, Any]]) -> Callable[[float, str], list[float]]:
    """Adapt `field(z_m, side) -> (E, H)` to the twelve floats the native module reads."""

    def sample(z_m: float, side: str) -> list[float]:
        result = _native._with_ieee(field, (z_m, side), None)
        try:
            e, h = result
            e = np.asarray(e, dtype=complex)
            h = np.asarray(h, dtype=complex)
        except (TypeError, ValueError) as error:
            raise InvalidInput(
                f"the field must return (E, H), each three complex components: {error}"
            ) from None
        if e.shape != (3,) or h.shape != (3,):
            raise InvalidInput(
                f"the field must return (E, H), each three complex components; got shapes {e.shape} and {h.shape}"
            )
        return [*e.real.tolist(), *e.imag.tolist(), *h.real.tolist(), *h.imag.tolist()]

    return sample


def power_overlap(
    first: GuidedBasis,
    first_mode: int,
    second: GuidedBasis,
    second_mode: int,
    origins_m: tuple[float, float] = (0.0, 0.0),
) -> PowerOverlap:
    """The power overlap of mode `first_mode` of `first` with mode `second_mode`
    of `second`, linear in the first, in W/m.

    The two bases may come from different stacks at one wavelength.
    `origins_m` places each basis's first interface in a common frame; the
    default aligns them. A different wavelength, a non-finite origin or a mode
    index out of range raises `InvalidInput`; field recovery raises
    `FieldsFailed`, and a quadrature over its budget `IntegrationFailed`.
    """
    text = _native.power_overlap(
        first._solver(), int(first_mode), second._solver(), int(second_mode), _origins(origins_m)
    )
    return PowerOverlap.from_dict(json.loads(text))


def power_overlap_sensitivity(
    first: GuidedBasis,
    first_mode: int,
    second: GuidedBasis,
    second_mode: int,
    first_parameter: Parameter | None,
    second_parameter: Parameter | None,
    origins_m: tuple[float, float] = (0.0, 0.0),
) -> PowerOverlapSensitivity:
    """The power overlap of two modes and its derivative when the first stack
    varies along `first_parameter` and the second along `second_parameter`
    (None holds that stack fixed), at one shared rate.

    At least one parameter must be set; two set parameters must share their
    unit; the wavelength varies on both sides or neither. Otherwise
    `InvalidInput`. Each stack's first interface moves with its parameter, so
    `(None, Parameter.translation())` is a relative translation and
    `(Parameter.translation(), Parameter.translation())` a common one. A
    derivative that cannot be formed (for example where coincident interfaces
    of the two stacks separate) is reported in `derivative_failure`, with the
    base overlap present.
    """

    def parameter(p: Parameter | None) -> str | None:
        return None if p is None else _dumps(p.to_dict())

    text = _native.power_overlap_sensitivity(
        first._solver(),
        int(first_mode),
        second._solver(),
        int(second_mode),
        parameter(first_parameter),
        parameter(second_parameter),
        _origins(origins_m),
    )
    return PowerOverlapSensitivity.from_dict(json.loads(text))


def reciprocity(
    first: GuidedBasis,
    first_mode: int,
    second: GuidedBasis,
    second_mode: int,
    origins_m: tuple[float, float] = (0.0, 0.0),
) -> Reciprocity:
    """The unconjugated, antisymmetric flux ∫ (E1 × H2 − E2 × H1) · x dz of two
    unit-power modes, in W/m, registered and checked as for `power_overlap`."""
    text = _native.reciprocity(
        first._solver(), int(first_mode), second._solver(), int(second_mode), _origins(origins_m)
    )
    return Reciprocity.from_dict(json.loads(text))


# ---------------------------------------------------------------- entry point


def enumerate_guided_modes(stack: Stack, request: GuidedRequest, strict: bool = False) -> GuidedBasis:
    """Enumerate the guided modes of `stack` for `request`.

    Partial coverage is a result, not an error: read `completeness`,
    `expected`, `found` and `unresolved` together. With `strict`, a result that
    is not certified complete raises `EnumerationIncomplete` (carrying its
    gaps) instead. Invalid inputs raise `InvalidInput`, and a stack closed by a
    `Pml` raises its subclass `UnsupportedTermination`; a failed enumeration
    raises `EnumerationFailed`.
    """
    resolved = GuidedInput.resolve(stack, request)
    native = _native.enumerate_guided_modes(resolved.to_json())
    basis = GuidedBasis.from_dict(json.loads(native.record_json()))
    object.__setattr__(basis, "_native", native)
    if strict and not basis.is_complete:
        raise EnumerationIncomplete(
            f"enumeration is {basis.completeness!r}: expected {basis.expected}, found "
            f"{basis.found}, {len(basis.unresolved)} unresolved interval(s)",
            basis.completeness,
            basis.unresolved,
        )
    return basis


# ---------------------------------------------------------------- sweeps


@dataclass(frozen=True)
class TrackedMode:
    """One mode followed through a sweep.

    `indices[k]` is its index in step k's basis, or None before `born` and from
    `lost_at` on. `cause` says why it was lost: "cutoff" (certified absent in a
    complete basis), "ambiguous" (two or more plausible continuations),
    "unmatched" (no plausible continuation) or "unresolved" (the basis at that
    step is incomplete). An identity is never reassigned to another mode.
    """

    label: str
    born: int
    indices: tuple[int | None, ...]
    lost_at: int | None
    cause: Literal["cutoff", "ambiguous", "unmatched", "unresolved"] | None


@dataclass(frozen=True, eq=False)
class GuidedSweep:
    """Counted bases at every step of a sweep and the modes followed through it."""

    bases: tuple[GuidedBasis, ...]
    modes: tuple[TrackedMode, ...]

    @property
    def n_eff(self) -> np.ndarray:
        """Effective indices, shape (modes, steps); nan where a mode is absent."""
        out = np.full((len(self.modes), len(self.bases)), np.nan, dtype=complex)
        for i, m in enumerate(self.modes):
            for k, index in enumerate(m.indices):
                if index is not None:
                    out[i, k] = self.bases[k].modes[index].n_eff
        return _readonly(out)


@dataclass(frozen=True)
class ModeContinuation:
    """One mode followed along its dispersion branch.

    `n_eff[k]` is its effective index at `wavelength_m[k]`, NaN from a stop on.
    `radii` are the station radii used (native chart units), and `shrinks`
    lists the crowded charts that were shrunk as (k0 in rad/m, root count).
    `stop_kind` is None, "neighbour_unresolved", "prediction_uncertain",
    "singularity_too_close", "root_count", "exterior" or "failed".
    """

    mode_index: int
    wavelength_m: np.ndarray
    n_eff: np.ndarray
    radii: tuple[float, ...]
    shrinks: tuple[tuple[float, int], ...]
    stop_kind: str | None
    stop_cause: str | None
    stop_wavelength_m: float | None

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModeContinuation:
        w = np.asarray(d["wavelength_m"], dtype=float)
        n = np.array(
            [
                np.nan if b is None else complex(b[0], b[1]) * wl / (2 * math.pi)
                for b, wl in zip(d["beta_rad_per_m"], w)
            ],
            dtype=complex,
        )
        stop = d["stop"]
        return cls(
            d["mode_index"],
            _readonly(w),
            _readonly(n),
            tuple(d["radii"]),
            tuple((float(k), int(c)) for k, c in d["shrinks"]),
            None if stop is None else stop["kind"],
            None if stop is None else stop["cause"],
            None if stop is None else stop["wavelength_m"],
        )


class _Identity:
    def __init__(self, label: str, born: int, index: int, steps: int) -> None:
        self.label, self.born = label, born
        self.indices: list[int | None] = [None] * steps
        self.indices[born] = index
        self.lost_at: int | None = None
        self.cause: str | None = None

    def lose(self, step: int, cause: str) -> None:
        self.lost_at, self.cause = step, cause

    def frozen(self) -> TrackedMode:
        return TrackedMode(self.label, self.born, tuple(self.indices), self.lost_at, self.cause)


def track_guided_modes(
    stacks: Sequence[Stack],
    request: GuidedRequest,
    parameter: Parameter | None = None,
    values: Sequence[float] | None = None,
    minimum_overlap_w_per_m: float = 0.2,
    ambiguity_margin: float = 0.01,
) -> GuidedSweep:
    """Follow the guided modes of a sequence of stacks at one wavelength.

    Each stack is enumerated (a counted basis at every step). Consecutive bases
    are matched by power overlap: a pair is plausible above
    `minimum_overlap_w_per_m` (unit-power modes overlap themselves at 1 W/m) and
    within `ambiguity_margin` of the best score on both sides. When `parameter`
    is given with its `values` (one per stack, SI), each mode's β predicted along
    it breaks overlap ties. Modes appearing later are followed from the step
    where they appear. Lossless coupled bases with open isotropic exteriors
    use full-vector unit-power profiles. Non-Hermitian tracking is unsupported.
    Contradictory scalar-order overlap edges are ambiguous,
    rather than silently replacing branch identity. Cutoff needs individual
    absence in a complete full-range scalar basis; restricted windows do not
    certify physical cutoff. Hybrid spectral-order changes are also treated
    conservatively as uncertainty, never as an index-selected replacement.
    Refine the caller-supplied stacks if ambiguous. Coupled derivative predictions
    accept thickness and real diagonal constitutive rates; tensor rotations
    are not accepted as prediction directions by this interface.
    """
    stacks = list(stacks)
    if not stacks:
        raise InvalidInput("at least one stack is required")
    if (parameter is None) != (values is None):
        raise InvalidInput("give parameter and values together")
    if values is not None and len(values) != len(stacks):
        raise InvalidInput(f"{len(values)} values for {len(stacks)} stacks")
    bases = [enumerate_guided_modes(s, request) for s in stacks]
    alive: list[_Identity] = []
    done: list[_Identity] = []
    steps = len(bases)
    for i, m in enumerate(bases[0].modes):
        alive.append(_Identity(m.label, 0, i, steps))
    for k in range(1, steps):
        prev, nxt = bases[k - 1], bases[k]
        text = _native.match_guided(
            prev._solver(),
            nxt._solver(),
            None if parameter is None else _dumps(parameter.to_dict()),
            0.0 if values is None else float(values[k]) - float(values[k - 1]),
            [0.0, 0.0],
            float(minimum_overlap_w_per_m),
            float(ambiguity_margin),
        )
        result = json.loads(text)
        forward = {s: d for s, d in result["matches"]}
        clustered = {s for sources, _ in result["ambiguous"] for s in sources}
        claimed = set(forward.values())
        for ident in list(alive):
            i = ident.indices[k - 1]
            if i in forward:
                ident.indices[k] = forward[i]
                continue
            if not nxt.is_complete:
                ident.lose(k, "unresolved")
            elif i in clustered:
                ident.lose(k, "ambiguous")
            elif (prev.is_complete and request.abs_beta_rad_per_m is None
                  and ident.label in ("TE", "TM")
                  and prev.labels[:i].count(ident.label) >= nxt.labels.count(ident.label)):
                # Complete full-range scalar order certifies this individual
                # branch absent from the eligible guided spectrum. A reduced
                # family count alone says nothing about a surviving fundamental.
                ident.lose(k, "cutoff")
            else:
                ident.lose(k, "unmatched")
            alive.remove(ident)
            done.append(ident)
        for j in result["unmatched_destination"]:
            if j not in claimed:
                alive.append(_Identity(nxt.modes[j].label, k, j, steps))
    identities = sorted(alive + done, key=lambda t: (t.born, t.indices[t.born]))
    return GuidedSweep(tuple(bases), tuple(t.frozen() for t in identities))


def _sweep_by_continuation(bases: list[GuidedBasis], wavelengths: list[float]) -> GuidedSweep:
    """Hybrid sweeps: identity is each mode's own branch, continued from the step
    where it first appears and matched to every later step's counted basis."""
    steps = len(bases)
    diffs = np.diff(wavelengths)
    if len(diffs) and not (np.all(diffs > 0) or np.all(diffs < 0)):
        raise InvalidInput("a hybrid sweep needs strictly monotone wavelengths")
    claimed: list[set[int]] = [set() for _ in bases]
    identities: list[_Identity] = []
    for born, basis in enumerate(bases):
        for i, mode in enumerate(basis.modes):
            if i in claimed[born]:
                continue
            ident = _Identity(mode.label, born, i, steps)
            claimed[born].add(i)
            identities.append(ident)
            if born + 1 == steps:
                continue
            if not basis.is_complete:
                ident.lose(born + 1, "unresolved")
                continue
            path = basis.continue_mode(i, wavelengths[born + 1 :])
            for offset, n in enumerate(path.n_eff):
                k = born + 1 + offset
                target = bases[k]
                if np.isnan(n):
                    if not target.is_complete:
                        cause = "unresolved"
                    elif path.stop_kind in ("neighbour_unresolved", "prediction_uncertain"):
                        cause = "ambiguous"
                    elif target.found < basis.found:
                        cause = "cutoff"
                    else:
                        cause = "unmatched"
                    ident.lose(k, cause)
                    break
                close = [
                    j
                    for j, m in enumerate(target.modes)
                    if abs(m.n_eff - n) <= 1e-7 * abs(n) and j not in claimed[k]
                ]
                if len(close) == 1:
                    ident.indices[k] = close[0]
                    claimed[k].add(close[0])
                    continue
                ident.lose(k, "unresolved" if not target.is_complete else "unmatched")
                break
    identities.sort(key=lambda t: (t.born, t.indices[t.born]))
    return GuidedSweep(tuple(bases), tuple(t.frozen() for t in identities))


def sweep_wavelength(
    stack: Stack, request: GuidedRequest, wavelengths_m: Sequence[float]
) -> GuidedSweep:
    """Enumerate the guided modes of `stack` at each wavelength and follow them.

    Identity is the label and order within a family: TE or TM modes of a
    separable stack are ordered by node count and cannot cross one another,
    and a TE/TM crossing is separated by label. When the bases hold hybrid
    modes (which can approach and anticross), identity is each mode's own
    dispersion branch (`continue_mode`), matched at every step to the counted
    basis; the wavelengths must then be monotone and the open exteriors
    isotropic. A mode lost to
    cutoff is certified absent; one lost in an incomplete basis is
    "unresolved". Modes appearing later are followed from where they appear.
    """
    wavelengths = [float(w) for w in wavelengths_m]
    if not wavelengths:
        raise InvalidInput("at least one wavelength is required")
    bases = [enumerate_guided_modes(stack, replace(request, wavelength_m=w)) for w in wavelengths]
    if any("hybrid" in b.labels for b in bases):
        return _sweep_by_continuation(bases, wavelengths)
    steps = len(bases)
    tracked: dict[tuple[str, int], _Identity] = {}
    for k, b in enumerate(bases):
        orders: dict[str, int] = {}
        present = set()
        for i, m in enumerate(b.modes):
            order = orders.get(m.label, 0)
            orders[m.label] = order + 1
            key = (m.label, order)
            present.add(key)
            ident = tracked.get(key)
            if ident is None:
                if b.is_complete or all(
                    g.abs_beta_rad_per_m[1] < abs(m.beta_rad_per_m) for g in b.unresolved
                ):
                    tracked[key] = _Identity(m.label, k, i, steps)
            elif ident.lost_at is None:
                ident.indices[k] = i
        for key, ident in tracked.items():
            if ident.lost_at is None and ident.born < k and ident.indices[k] is None:
                try:
                    b.mode(*key)
                except ModeAbsent:
                    ident.lose(k, "cutoff")
                except EnumerationIncomplete:
                    ident.lose(k, "unresolved")
                else:  # present in the basis but its order is not certified
                    ident.lose(k, "unresolved")
            elif ident.lost_at is None and key in present and not b.is_complete:
                # Keep only orders the basis certifies.
                try:
                    b.mode(*key)
                except EnumerationIncomplete:
                    ident.indices[k] = None
                    ident.lose(k, "unresolved")
    identities = sorted(tracked.values(), key=lambda t: (t.born, t.label, t.indices[t.born]))
    return GuidedSweep(tuple(bases), tuple(t.frozen() for t in identities))



# ---------------------------------------------------------------- modal bases

DEFINITIONS: Mapping[str, str] = MappingProxyType(json.loads(_native.definitions()))
"""The pairing, normalisation, sign, ordering and near-degenerate definitions
every modal basis, profile and basis pairing carries."""

_Rect = tuple[tuple[float, float], tuple[float, float]]


def _rect(r: Sequence[Sequence[float]]) -> _Rect:
    return ((float(r[0][0]), float(r[0][1])), (float(r[1][0]), float(r[1][1])))


def _bounds(pair: Sequence[float]) -> tuple[float, float]:
    low, high = pair
    return (float(low), float(high))


@dataclass(frozen=True)
class BetaWindow:
    """A rectangle of the complex β plane in rad/m, for stacks closed on both
    sides: Re β in `re_rad_per_m`, Im β in `im_rad_per_m`, each ascending."""

    re_rad_per_m: tuple[float, float]
    im_rad_per_m: tuple[float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "re_rad_per_m", _bounds(self.re_rad_per_m))
        object.__setattr__(self, "im_rad_per_m", _bounds(self.im_rad_per_m))

    @classmethod
    def forward(
        cls, beta_max_rad_per_m: float, decay_max_rad_per_m: float, margin_rad_per_m: float
    ) -> BetaWindow:
        """Re β in [−margin, beta_max], Im β in [−margin, decay_max]: real and
        imaginary roots of a lossless stack lie strictly inside, and the window
        meets its mirror image only in the square |Re β|, |Im β| ≤ margin."""
        return cls((-margin_rad_per_m, beta_max_rad_per_m), (-margin_rad_per_m, decay_max_rad_per_m))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "wavenumber",
            "re_rad_per_m": list(self.re_rad_per_m),
            "im_rad_per_m": list(self.im_rad_per_m),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BetaWindow:
        if d.get("kind") != "wavenumber":
            raise InvalidInput(f"not a wavenumber window: {d.get('kind')!r}")
        return cls(tuple(d["re_rad_per_m"]), tuple(d["im_rad_per_m"]))


@dataclass(frozen=True)
class ChartWindow:
    """A rectangle in the dimensionless conformal coordinate z, for stacks
    with an open side: Re z in `re`, Im z in `im`, each ascending, less than
    one period, 2π, tall. With one open side β² = k0² (χ + e^{2z}) and
    κ = i k0 e^z; with two, β² = k0² (s + e^{2z} + r² e^{−2z}),
    κ_L,R = i k0 (e^z ∓ r e^{−z}), r = (χ_L − χ_R)/4, s = (χ_L + χ_R)/2.
    `chart_window_covering` builds one from a β rectangle on stated sheets."""

    re: tuple[float, float]
    im: tuple[float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "re", _bounds(self.re))
        object.__setattr__(self, "im", _bounds(self.im))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "chart", "re": list(self.re), "im": list(self.im)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ChartWindow:
        if d.get("kind") != "chart":
            raise InvalidInput(f"not a chart window: {d.get('kind')!r}")
        return cls(tuple(d["re"]), tuple(d["im"]))


def _window(d: Mapping[str, Any]) -> BetaWindow | ChartWindow:
    return ChartWindow.from_dict(d) if d.get("kind") == "chart" else BetaWindow.from_dict(d)


@dataclass(frozen=True, eq=False)
class ModalBasisInput(_Record):
    """The canonical input of a modal basis, with the near-degeneracy gap resolved."""

    stack: Stack
    wavelength_m: float
    family: Literal["TE", "TM", "all"]
    window: BetaWindow | ChartWindow
    degeneracy_gap_rad_per_m: float | None = None
    self_pairing_rtol: float = 1e-8
    finite_distance_fields: bool = False
    field_characteristic_limit: float | None = None
    _kind = "modal_basis_input"

    def resolve(self) -> ModalBasisInput:
        """Validate, resolving the default gap (1e-6 k0)."""
        canonical = _native.normalise_modal_basis_input(_dumps(self.to_dict()))
        return ModalBasisInput.from_dict(json.loads(canonical))

    def to_dict(self) -> dict[str, Any]:
        gap = self.degeneracy_gap_rad_per_m
        return {
            "schema": "lamina.modal_basis_input",
            "schema_version": SCHEMA_VERSION,
            "stack": self.stack.to_dict(),
            "wavelength_m": float(self.wavelength_m),
            "family": self.family,
            "window": self.window.to_dict(),
            "degeneracy_gap_rad_per_m": None if gap is None else float(gap),
            "self_pairing_rtol": float(self.self_pairing_rtol),
            **({"finite_distance_fields": True} if self.finite_distance_fields else {}),
            **({"field_characteristic_limit": float(self.field_characteristic_limit)} if self.field_characteristic_limit is not None else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModalBasisInput:
        return cls(
            Stack.from_dict(d["stack"]),
            d["wavelength_m"],
            d["family"],
            _window(d["window"]),
            d["degeneracy_gap_rad_per_m"],
            d["self_pairing_rtol"],
            d.get("finite_distance_fields", False),
            d.get("field_characteristic_limit"),
        )


@dataclass(frozen=True)
class UnresolvedRegion:
    """A region of the window that did not end as accepted modes, and why:
    "boundary_root", "non_integer_count", "budget", "refinement",
    "multiplicity", "cutoff", "scale" (a PML scale out of range) or
    "branch_point" (a root whose exterior wavevector on an open side is
    within 1e-4 k0 of zero, where its self-pairing tail diverges). `bounds`
    is in the chart's coordinate (rad/m on the wavenumber chart,
    dimensionless z on a conformal chart); `count` is the number of zeros
    counted inside."""

    bounds: _Rect
    beta_image_rad_per_m: _Rect
    count: int | None
    cause: str
    detail: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bounds": [list(b) for b in self.bounds],
            "beta_image_rad_per_m": [list(b) for b in self.beta_image_rad_per_m],
            "count": self.count,
            "cause": self.cause,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> UnresolvedRegion:
        return cls(_rect(d["bounds"]), _rect(d["beta_image_rad_per_m"]), d["count"], d["cause"], d["detail"])


@dataclass(frozen=True)
class BasisMode:
    """One mode of a modal basis. `normalisation` is "unit" (⟨f, f⟩ = 1 W/m)
    or "ill_conditioned" (|⟨u, u⟩| below the threshold of the field scale: no
    normalised fields). `sign_margin` is |Re ℓ| / max |Ey + Z0 Hy|. `sheet`
    gives each open side's sheet, "proper" (Im κ > 0, decaying) or
    "improper" (growing), None for a closed side; `mode_type` is "closed"
    without open sides, else "guided" or "leaky"."""

    index: int
    beta_rad_per_m: complex
    n_eff: complex
    mode_type: str
    direction: Literal["forward", "backward"]
    sheet: tuple[str | None, str | None]
    residual: float
    self_pairing_raw_w_per_m: complex
    normalisation: Literal["unit", "ill_conditioned"]
    self_pairing_ratio: float
    sign_reference: Literal["first_interface", "wall_on_first_interface"]
    sign_margin: float | None
    sign_ambiguous: bool
    field_qualification: dict[str, Any] | None = None
    source_backend: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            **{k: v for k, v in self.__dict__.items() if k not in {"field_qualification", "source_backend"} or v is not None},
            "beta_rad_per_m": _pair(self.beta_rad_per_m),
            "n_eff": _pair(self.n_eff),
            "sheet": list(self.sheet),
            "self_pairing_raw_w_per_m": _pair(self.self_pairing_raw_w_per_m),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BasisMode:
        return cls(**{
            **d,
            "beta_rad_per_m": _c(d["beta_rad_per_m"]),
            "n_eff": _c(d["n_eff"]),
            "sheet": tuple(d["sheet"]),
            "self_pairing_raw_w_per_m": _c(d["self_pairing_raw_w_per_m"]),
        })


@dataclass(frozen=True)
class PartialModalBasis:
    """Accepted coupled points retained after postprocessing failure.

    Counts describe discovery only. Fields use an arbitrary homogeneous seed,
    with no unit-power, unit-pairing or physical pole-normalisation claim.
    """
    input: ModalBasisInput
    _native: Any = field(repr=False, compare=False)

    @property
    def evidence(self) -> Mapping[str, Any]:
        return MappingProxyType(json.loads(self._native.metadata_json()))

    @property
    def expected(self) -> int | None:
        return self.evidence["expected"]

    @property
    def found(self) -> int:
        return self.evidence["found"]

    @property
    def beta_rad_per_m(self) -> tuple[complex, ...]:
        return tuple(_c(m["beta_rad_per_m"]) for m in self.evidence["modes"])

    def field_arrays(self, z_m, modes=None, side="+z", *, amplitude=1+0j, characteristic_limit=None):
        """Arbitrary-gauge complex128 E/H, shape (modes, samples, 3), in V/m and A/m.

        Stored field limits remain in force unless explicitly overridden.
        An override never changes or re-refines the accepted roots.
        """
        z = _positions(z_m)
        indices = list(range(self.found)) if modes is None else [int(i) for i in modes]
        a = complex(amplitude)
        e, h = self._native.field_arrays(indices, z.astype("<f8").tobytes(), side, (a.real,a.imag), characteristic_limit)
        shape = (len(indices), len(z), 3)
        return tuple(np.frombuffer(v, dtype="<c16").reshape(shape) for v in (e,h))


@dataclass(frozen=True, eq=False)
class ModalBasis(_Record):
    """Every mode of a stack in a window, with its evidence: a β window for a
    stack closed by walls or PMLs ("wavenumber" chart, scope "discrete"), a
    chart window for one with an open side ("one_exterior" or
    "two_exterior" chart, scope "discrete_without_continuum": the guided and
    leaky modes in the window, never the radiation continuum, so they do not
    span the stack's fields).

    `expected` is the count from the argument principle over the window
    boundary and `found` the distinct accepted modes. `status` is "complete"
    when they agree, nothing is unresolved and every mode is normalised;
    "count_failed" when the boundary count failed; else "incomplete". Modes
    are in the order of `definitions["ordering"]`; `groups` lists the
    near-degenerate groups, whose members form an unconjugated Löwdin basis.
    """

    conventions: Mapping[str, str]
    definitions: Mapping[str, str]
    assumption: str
    input: ModalBasisInput
    input_hash: str
    k0_rad_per_m: float
    chart: str
    window_beta_image_rad_per_m: _Rect
    scope: str
    status: Literal["complete", "incomplete", "count_failed"]
    expected: int | None
    found: int
    unresolved: tuple[UnresolvedRegion, ...]
    groups: tuple[tuple[int, ...], ...]
    modes: tuple[BasisMode, ...]
    _kind = "modal_basis"

    @property
    def is_complete(self) -> bool:
        return self.status == "complete"

    @property
    def beta_rad_per_m(self) -> np.ndarray:
        return _readonly(np.array([m.beta_rad_per_m for m in self.modes], dtype=complex))

    def __len__(self) -> int:
        return len(self.modes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "lamina.modal_basis",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "definitions": dict(self.definitions),
            "assumption": self.assumption,
            "input": self.input.to_dict(),
            "input_hash": self.input_hash,
            "k0_rad_per_m": self.k0_rad_per_m,
            "chart": self.chart,
            "window_beta_image_rad_per_m": [list(b) for b in self.window_beta_image_rad_per_m],
            "scope": self.scope,
            "status": self.status,
            "expected": self.expected,
            "found": self.found,
            "unresolved": [r.to_dict() for r in self.unresolved],
            "groups": [list(g) for g in self.groups],
            "modes": [m.to_dict() for m in self.modes],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModalBasis:
        return cls(
            MappingProxyType(dict(d["conventions"])),
            MappingProxyType(dict(d["definitions"])),
            d["assumption"],
            ModalBasisInput.from_dict(d["input"]),
            d["input_hash"],
            d["k0_rad_per_m"],
            d["chart"],
            _rect(d["window_beta_image_rad_per_m"]),
            d["scope"],
            d["status"],
            d["expected"],
            d["found"],
            tuple(UnresolvedRegion.from_dict(r) for r in d["unresolved"]),
            tuple(tuple(g) for g in d["groups"]),
            tuple(BasisMode.from_dict(m) for m in d["modes"]),
        )

    def _solver(self) -> Any:
        native = self.__dict__.get("_native")
        if native is None:
            # A deserialised basis: re-solve its input and insist on the same result.
            native = _native.modal_basis(self.input.to_json())
            if native.record_json() != self.to_json():
                raise LaminaError("re-solving the stored input did not reproduce this basis")
            object.__setattr__(self, "_native", native)
        return native

    def profile(
        self, mode: int, z_m: Sequence[float] | np.ndarray, side: str = "+z"
    ) -> ModalProfile:
        """Normalised E and H of one mode at positions z (m), with each sample's
        region. A position beyond a wall, or an ill-conditioned mode, raises
        `InvalidInput`.

        `side` picks the one-sided limit of a sample exactly on an interface:
        "+z" (default) the region above it, "-z" the region below. Positions
        are compared with the interfaces in metres, so a position one ulp
        away from an interface is not on it.
        """
        z = _positions(z_m)
        return ModalProfile.from_dict(json.loads(self._solver().profile(int(mode), z.tolist(), side)))

    def field_arrays(
        self,
        z_m: Sequence[float] | np.ndarray,
        modes: Sequence[int] | None = None,
        side: str = "+z",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Normalised E (V/m) and H (A/m) of `modes` (default: all) at positions
        z (m), as complex128 arrays of shape (n_modes, n_points, 3), identical to
        `profile` mode by mode, with the interpreter lock released.

        `side` picks the one-sided limit of a sample exactly on an interface:
        "+z" (default) the region above it, "-z" the region below. Positions
        are compared with the interfaces in metres, so a position one ulp
        away from an interface is not on it.
        """
        return _field_arrays(self._solver(), z_m, self.modes if modes is None else modes, side)


    def refine_beta(self, mode_index: int, relative_tolerance: float = 0.01,
                    absolute_tolerance_rad_per_m: float = 0.0,
                    matching_z_m: float | None = None, max_updates: int = 16) -> BetaRefinement:
        """Explicit physical-beta finishing with separately retained evidence.

        The basis, raw modal coordinates and existing records are unchanged.
        Initially supports isolated fixed-frequency scalar/separable isotropic
        poles in lossless open stacks with an eligible matching chart. Raises
        RefinementFailed when support or numerical qualification is unavailable.
        Component indicators are empirical, not rigorous error bounds.
        """
        text = self._solver().refine_beta(int(mode_index), float(relative_tolerance),
            float(absolute_tolerance_rad_per_m),
            None if matching_z_m is None else float(matching_z_m), int(max_updates))
        return BetaRefinement.from_dict(json.loads(text))

    def beta_accuracy(self, mode_index: int, relative_tolerance: float = 0.01,
                      absolute_tolerance_rad_per_m: float = 0.0) -> BetaAccuracy:
        """Assess the numerical resolution of beta's real and imaginary parts.

        The retained source gauge and a derivative-confirmed native round-off
        floor are required. Missing evidence raises `AccuracyUnavailable`.
        The result is an empirical indicator, not a rigorous error bound.
        Raw mode values, field qualification and count completeness are unchanged.
        Use `quality.imaginary.require_value()` before attenuation calculations.
        The local analytic-domain convention is the same as for sensitivities.
        """
        text = self._solver().beta_accuracy(int(mode_index), float(relative_tolerance),
                                          float(absolute_tolerance_rad_per_m))
        return BetaAccuracy.from_dict(json.loads(text))

    def field_integrals(
        self,
        first_mode: int,
        second_mode: int | None = None,
        forms: Sequence[str | Mapping[str, Any]] = ("cross",),
    ) -> FieldIntegrals:
        """Closed-form region integrals of two modes of this basis at its own
        normalisation: unit unconjugated self-pairing, so "cross" sums to 1 W/m on
        the diagonal. Forms are as for `GuidedBasis.field_integrals`. Scalar
        and coupled bases use their retained field space. This bilinear scale
        is not unit Hermitian power or physical pole normalisation; request
        "power_flux" to measure the former. Distinct coupled fields need not
        be orthogonal under every requested form. Energy entries retain their
        defined constitutive weights; no dispersive stored-energy correction
        is inferred.

        Leaky modes (fields growing into an open exterior) and ill-conditioned
        modes raise `InvalidInput`; a PML side raises `UnsupportedTermination`.

        Nearly degenerate modes (a weakly coupled pair) are individually
        ill-conditioned: their roots are pinned only to the characteristic's
        residual floor, and each mode's field is uncertain by about that error
        over their splitting. Integrals and sampled profiles then agree to
        roughly 1e-8 at splitting/β ≈ 5e-7 and to 1e-11 or better above
        splitting/β ≈ 2e-4 (any coupler with a coupling length under a
        millimetre). Their span stays well conditioned.
        """
        second = first_mode if second_mode is None else second_mode
        text = self._solver().field_integrals(int(first_mode), int(second), _form_specs(forms))
        return FieldIntegrals.from_dict(json.loads(text))

    def project_field(
        self,
        field: Callable[[float, str], tuple[Any, Any]],
        support_m: tuple[float, float],
        interfaces_m: Sequence[float] = (),
        origin_m: float = 0.0,
        rank_rtol: float = 1e-8,
        field_id: str | None = None,
        exterior: tuple[Sequence[ExteriorWave], Sequence[ExteriorWave]] = ((), ()),
    ) -> BasisProjection:
        """Expand a supplied field F in this basis's normalised modes f_m.

        The modes are normalised to unit unconjugated self-pairing and the
        pairing is the unconjugated form, the one that matches that
        normalisation (see `PowerNormalisation`).

        Solves G a = b with G[m, n] = ⟨f_m, f_n⟩ and b[m] = ⟨f_m, F⟩, both under
        the unconjugated pairing of `definitions`, on the basis's partition with
        the support ends and `interfaces_m` added: along the stretched
        coordinate in a PML and with continued tails on open sides.

        `field(z_m, side)` returns `(E, H)` as for `GuidedBasis.project_field`.
        Inside a PML it is the exterior solution continued to the stretched
        coordinate, as `profile` gives it; a field of the equivalent medium in
        real z has its normal components divided by the stretch first. It
        vanishes outside `support_m`, which must stay within the walls. On an
        open side whose support edge lies at or beyond the outermost interface,
        `exterior` may state the field beyond the edge as `ExteriorWave`s,
        (left, right); a field built from leaky modes needs them.

        The record holds the Gram matrix, its singular values, condition number
        and defect, and at full rank the coefficients, the equation residual
        and the reconstruction residual: the field scale of F − Σ a_m f_m over
        the bounded partition. `residual_includes_continuum` is True for a
        basis of a stack with an open side: its modes never span the fields,
        so the residual then includes F's radiation content and is physical,
        not numerical. An incomplete basis is accepted; read `status`.
        """
        lo, hi = support_m
        left, right = exterior
        text = self._solver().project_field(
            _field_sampler(field),
            [float(lo), float(hi)],
            [float(z) for z in interfaces_m],
            float(origin_m),
            float(rank_rtol),
            _dumps([[w.to_dict() for w in left], [w.to_dict() for w in right]]),
            None if field_id is None else str(field_id),
        )
        return BasisProjection.from_dict(json.loads(text))

    def project_tabulated(
        self,
        coordinates_m: Sequence[float] | np.ndarray,
        electric_v_per_m: Any,
        magnetic_a_per_m: Any,
        rule: str = "quadratic",
        origin_m: float = 0.0,
        rank_rtol: float = 1e-8,
        field_id: str | None = None,
    ) -> BasisProjection:
        """Expand tabulated field data in this basis's normalised modes, under
        the unconjugated pairing.

        `rule` declares how the data reconstruct the field F:

        - "linear": linear between consecutive positions `coordinates_m`.
        - "quadratic": quadratic through consecutive triples; each run between
          repeated positions needs an even number of intervals.
        - "cell_average": constant over each cell; `coordinates_m` are the cell
          edges and E, H hold one average per cell.

        E (V/m) and H (A/m) have shape (n, 3). For a point rule, a position given
        twice holds the -z then the +z limit there. Every material interface
        inside the support must be such a repeated position (or a cell edge), or
        `InvalidInput` is raised: F is never reconstructed across a
        discontinuity. F vanishes outside the data. The reconstruction is
        integrated against each mode accurately, so its error is the declared
        reconstruction's alone (about h^2 for linear and cell averages, h^3 to h^4
        for quadratic). A stack with a PML side raises `InvalidInput`.

        The result is the record of `project_field`, with `interfaces_m` the
        data's break points and `reconstruction` naming the rule.
        """
        z = _positions(coordinates_m)
        arrays = []
        for name, values in (("electric_v_per_m", electric_v_per_m), ("magnetic_a_per_m", magnetic_a_per_m)):
            a = np.asarray(values, dtype=complex)
            if a.ndim != 2 or a.shape[1] != 3:
                raise InvalidInput(f"{name} must have shape (n, 3), got {a.shape}")
            arrays.append(np.ascontiguousarray(a.astype("<c16")).tobytes())
        text = self._solver().project_tabulated(
            str(rule),
            z.tolist(),
            arrays[0],
            arrays[1],
            float(origin_m),
            float(rank_rtol),
            None if field_id is None else str(field_id),
        )
        return BasisProjection.from_dict(json.loads(text))

    def local_coupling(self, parameter: Parameter, gap_rad_per_m: float | None = None) -> BasisLocalCoupling:
        """The perturbation matrix and coupling coefficients of this basis's
        normalised modes along a fixed-wavelength `parameter`.

        `perturbation_matrix_rad_per_m` is complex symmetric, its diagonal each
        mode's dβ/dp; `coefficients[m, n]` = K[m, n] / (β_n − β_m) is the rate of
        the pairing of mode m with the moving mode n. Modes whose propagation
        constants differ by at most `gap_rad_per_m` (default: the basis's
        degeneracy gap) form `groups` whose mutual coefficients, like the
        diagonal, are absent. A wavelength or permeability parameter, or one
        moving an interface against a wall or PML, raises `InvalidInput`.
        """
        gap = None if gap_rad_per_m is None else float(gap_rad_per_m)
        text = self._solver().local_coupling(_dumps(parameter.to_dict()), gap)
        return BasisLocalCoupling.from_dict(json.loads(text))


@dataclass(frozen=True)
class ExteriorWave:
    """One exterior wave of a supplied field beyond its support on an open
    side: E and H at the support edge (three complex components each, V/m and
    A/m) times exp(iκζ) at outward distance ζ, κ in rad/m on either sheet."""

    kappa_rad_per_m: complex
    electric_v_per_m: tuple[complex, complex, complex]
    magnetic_a_per_m: tuple[complex, complex, complex]

    def to_dict(self) -> dict[str, Any]:
        e = np.asarray(self.electric_v_per_m, dtype=complex)
        h = np.asarray(self.magnetic_a_per_m, dtype=complex)
        if e.shape != (3,) or h.shape != (3,):
            raise InvalidInput("an ExteriorWave's E and H each have three complex components")
        return {
            "kappa_rad_per_m": _pair(complex(self.kappa_rad_per_m)),
            "electric_real": e.real.tolist(),
            "electric_imag": e.imag.tolist(),
            "magnetic_real": h.real.tolist(),
            "magnetic_imag": h.imag.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ExteriorWave:
        e = tuple(complex(r, i) for r, i in zip(d["electric_real"], d["electric_imag"]))
        h = tuple(complex(r, i) for r, i in zip(d["magnetic_real"], d["magnetic_imag"]))
        return cls(_c(d["kappa_rad_per_m"]), e, h)  # type: ignore[arg-type]


@dataclass(frozen=True, eq=False)
class ModalProfile(_Record):
    """Normalised fields of one basis mode; arrays have shape (n, 3): (x, y, z).
    `region` names each sample's region: "layer", "gap", "pml" or "exterior".

    For a stack with a PML side, `stretched_z_m` and `stretch` give each
    sample's stretched coordinate z̃ and stretch s (nan outside a PML), and
    `pml_fields` states what the fields are there: the exterior solution
    continued to z̃; the equivalent medium in real z has the same tangential
    components and normal components s E_z and s H_z. All three are None for
    a stack without a PML."""

    conventions: Mapping[str, str]
    definitions: Mapping[str, str]
    input_hash: str
    mode_index: int
    beta_rad_per_m: complex
    z_m: np.ndarray
    region: tuple[str, ...]
    electric_v_per_m: np.ndarray
    magnetic_a_per_m: np.ndarray
    stretched_z_m: np.ndarray | None = None
    stretch: np.ndarray | None = None
    pml_fields: str | None = None
    interface_side: str = "+z"
    field_qualification: Mapping[str, Any] | None = None
    _kind = "modal_profile"

    def to_dict(self) -> dict[str, Any]:
        e, h = self.electric_v_per_m, self.magnetic_a_per_m
        return {
            **({"field_qualification": dict(self.field_qualification)} if self.field_qualification is not None else {}),
            "schema": "lamina.modal_profile",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "definitions": dict(self.definitions),
            "input_hash": self.input_hash,
            "mode_index": self.mode_index,
            "beta_rad_per_m": _pair(self.beta_rad_per_m),
            "z_m": self.z_m.tolist(),
            "region": list(self.region),
            "electric_real": e.real.tolist(),
            "electric_imag": e.imag.tolist(),
            "magnetic_real": h.real.tolist(),
            "magnetic_imag": h.imag.tolist(),
            **(
                {}
                if self.pml_fields is None
                else {
                    "pml": {
                        "fields": self.pml_fields,
                        "stretched_z_m": _pml_samples(self.stretched_z_m),
                        "stretch": _pml_samples(self.stretch),
                    }
                }
            ),
            **({"interface_side": "-z"} if self.interface_side == "-z" else {}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModalProfile:
        pml = d.get("pml")
        return cls(
            MappingProxyType(dict(d["conventions"])),
            MappingProxyType(dict(d["definitions"])),
            d["input_hash"],
            d["mode_index"],
            _c(d["beta_rad_per_m"]),
            _readonly(np.asarray(d["z_m"], dtype=float)),
            tuple(d["region"]),
            _components(d["electric_real"], d["electric_imag"]),
            _components(d["magnetic_real"], d["magnetic_imag"]),
            None if pml is None else _pml_array(pml["stretched_z_m"]),
            None if pml is None else _pml_array(pml["stretch"]),
            None if pml is None else pml["fields"],
            d.get("interface_side", "+z"),
            d.get("field_qualification"),
        )


def _pml_array(values: Sequence[Sequence[float] | None]) -> np.ndarray:
    """Complex samples with nan where the record has null."""
    nan = complex(math.nan, math.nan)
    return _readonly(np.array([nan if v is None else _c(v) for v in values], dtype=complex))


def _pml_samples(values: np.ndarray | None) -> list[list[float] | None]:
    return [None if np.isnan(v) else _pair(v) for v in (values if values is not None else [])]


@dataclass(frozen=True, eq=False)
class BasisPairing(_Record):
    """Both pairing matrices between the normalised modes of two bases, in W/m:
    row i is mode `rows[i]` of the first basis, column j mode `columns[j]` of
    the second. Absent conjugated entries are nan, with their cause in
    `conjugated_absent`. `leading_condition_numbers[k]` is the condition number
    of the unconjugated matrix's leading (k + 1) × (k + 1) block and
    `self_defects` each basis's max |G − I| on the same grid."""

    conventions: Mapping[str, str]
    definitions: Mapping[str, str]
    first_input_hash: str
    second_input_hash: str
    origins_m: tuple[float, float]
    rows: tuple[int, ...]
    columns: tuple[int, ...]
    unconjugated_w_per_m: np.ndarray
    conjugated_w_per_m: np.ndarray
    conjugated_absent: tuple[tuple[str | None, ...], ...]
    singular_values_w_per_m: np.ndarray
    leading_condition_numbers: np.ndarray
    self_defects: tuple[float, float]
    sample_count: int
    quadrature_change_w_per_m: float
    status: tuple[str, str]
    scope: tuple[str, str]
    _kind = "basis_pairing"

    def to_dict(self) -> dict[str, Any]:
        u, c = self.unconjugated_w_per_m, self.conjugated_w_per_m
        present = np.array([[a is None for a in row] for row in self.conjugated_absent], dtype=bool)
        present = present.reshape(c.shape)
        return {
            "schema": "lamina.basis_pairing",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "definitions": dict(self.definitions),
            "first_input_hash": self.first_input_hash,
            "second_input_hash": self.second_input_hash,
            "origins_m": list(self.origins_m),
            "rows": list(self.rows),
            "columns": list(self.columns),
            "unconjugated_real": u.real.tolist(),
            "unconjugated_imag": u.imag.tolist(),
            "conjugated_real": _optional_rows(c.real, present),
            "conjugated_imag": _optional_rows(c.imag, present),
            "conjugated_absent": [list(row) for row in self.conjugated_absent],
            "singular_values_w_per_m": self.singular_values_w_per_m.tolist(),
            "leading_condition_numbers": self.leading_condition_numbers.tolist(),
            "self_defects": list(self.self_defects),
            "sample_count": self.sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
            "status": list(self.status),
            "scope": list(self.scope),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BasisPairing:
        shape = (len(d["rows"]), len(d["columns"]))
        conjugated = _optional_matrix(d["conjugated_real"]).reshape(shape) + 1j * _optional_matrix(
            d["conjugated_imag"]
        ).reshape(shape)
        return cls(
            MappingProxyType(dict(d["conventions"])),
            MappingProxyType(dict(d["definitions"])),
            d["first_input_hash"],
            d["second_input_hash"],
            tuple(d["origins_m"]),
            tuple(d["rows"]),
            tuple(d["columns"]),
            _readonly(_complex_matrix(d["unconjugated_real"], d["unconjugated_imag"]).reshape(shape)),
            _readonly(conjugated),
            tuple(tuple(row) for row in d["conjugated_absent"]),
            _readonly(np.asarray(d["singular_values_w_per_m"], dtype=float)),
            _readonly(np.asarray(d["leading_condition_numbers"], dtype=float)),
            tuple(d["self_defects"]),
            d["sample_count"],
            d["quadrature_change_w_per_m"],
            tuple(d["status"]),
            tuple(d["scope"]),
        )


@dataclass(frozen=True, eq=False)
class BasisProjection(_Record):
    """A supplied field expanded in the normalised modes of a modal basis.

    `modes` are the basis indices of the rows and columns of `gram_w_per_m`
    (⟨f_m, f_n⟩) and of `right_hand_side_w_per_m` (⟨f_m, F⟩). `rank` counts
    the singular values above `rank_rtol` times the largest; below full rank
    `coefficients`, `condition_number`, `equation_residual_w_per_m`,
    `residual_scale_w_per_m` and `relative_residual` are None. The field and
    residual scales are (1/4Z0) ∫ (|E|² + |Z0 H|²) dz over the bounded
    partition; `relative_residual` is the square root of their ratio (None
    for a zero field). `residual_includes_continuum` states that the basis
    has no radiation continuum, so the residual holds F's radiation content.
    """

    conventions: Mapping[str, str]
    definitions: Mapping[str, str]
    definition: str
    assumption: str
    input_hash: str
    field_id: str | None
    support_m: tuple[float, float]
    interfaces_m: tuple[float, ...]
    origin_m: float
    exterior: tuple[tuple[ExteriorWave, ...], tuple[ExteriorWave, ...]]
    rank_rtol: float
    modes: tuple[int, ...]
    gram_w_per_m: np.ndarray
    right_hand_side_w_per_m: np.ndarray
    rank: int
    singular_values_w_per_m: np.ndarray
    gram_defect: float
    partition_m: np.ndarray
    field_sample_count: int
    sample_count: int
    quadrature_change_w_per_m: float
    coefficients: np.ndarray | None
    condition_number: float | None
    equation_residual_w_per_m: float | None
    field_scale_w_per_m: float
    residual_scale_w_per_m: float | None
    relative_residual: float | None
    residual_includes_continuum: bool
    status: str
    scope: str
    reconstruction: str | None = None
    _kind = "basis_projection"

    @property
    def is_full_rank(self) -> bool:
        return self.coefficients is not None

    def to_dict(self) -> dict[str, Any]:
        g, b, c = self.gram_w_per_m, self.right_hand_side_w_per_m, self.coefficients
        return {
            "schema": "lamina.basis_projection",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "definitions": dict(self.definitions),
            "definition": self.definition,
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "field_id": self.field_id,
            "support_m": list(self.support_m),
            "interfaces_m": list(self.interfaces_m),
            "origin_m": self.origin_m,
            "exterior": [[w.to_dict() for w in side] for side in self.exterior],
            "rank_rtol": self.rank_rtol,
            "modes": list(self.modes),
            "gram_real": g.real.tolist(),
            "gram_imag": g.imag.tolist(),
            "right_hand_side_real": b.real.tolist(),
            "right_hand_side_imag": b.imag.tolist(),
            "rank": self.rank,
            "singular_values_w_per_m": self.singular_values_w_per_m.tolist(),
            "gram_defect": self.gram_defect,
            "partition_m": self.partition_m.tolist(),
            "field_sample_count": self.field_sample_count,
            "sample_count": self.sample_count,
            "quadrature_change_w_per_m": self.quadrature_change_w_per_m,
            "coefficients_real": None if c is None else c.real.tolist(),
            "coefficients_imag": None if c is None else c.imag.tolist(),
            "condition_number": self.condition_number,
            "equation_residual_w_per_m": self.equation_residual_w_per_m,
            "field_scale_w_per_m": self.field_scale_w_per_m,
            "residual_scale_w_per_m": self.residual_scale_w_per_m,
            "relative_residual": self.relative_residual,
            "residual_includes_continuum": self.residual_includes_continuum,
            "status": self.status,
            "scope": self.scope,
            **({} if self.reconstruction is None else {"reconstruction": self.reconstruction}),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BasisProjection:
        c_re, c_im = d["coefficients_real"], d["coefficients_imag"]
        coefficients = None if c_re is None or c_im is None else _complex_vector(c_re, c_im)
        left, right = d["exterior"]
        return cls(
            MappingProxyType(dict(d["conventions"])),
            MappingProxyType(dict(d["definitions"])),
            d["definition"],
            d["assumption"],
            d["input_hash"],
            d["field_id"],
            tuple(d["support_m"]),
            tuple(d["interfaces_m"]),
            d["origin_m"],
            (
                tuple(ExteriorWave.from_dict(w) for w in left),
                tuple(ExteriorWave.from_dict(w) for w in right),
            ),
            d["rank_rtol"],
            tuple(d["modes"]),
            _complex_matrix(d["gram_real"], d["gram_imag"]),
            _complex_vector(d["right_hand_side_real"], d["right_hand_side_imag"]),
            d["rank"],
            _readonly(np.asarray(d["singular_values_w_per_m"], dtype=float)),
            d["gram_defect"],
            _readonly(np.asarray(d["partition_m"], dtype=float)),
            d["field_sample_count"],
            d["sample_count"],
            d["quadrature_change_w_per_m"],
            coefficients,
            d["condition_number"],
            d["equation_residual_w_per_m"],
            d["field_scale_w_per_m"],
            d["residual_scale_w_per_m"],
            d["relative_residual"],
            d["residual_includes_continuum"],
            d["status"],
            d["scope"],
            d.get("reconstruction"),
        )


@dataclass(frozen=True, eq=False)
class BasisLocalCoupling(_Record):
    """The local coupling of a modal basis along one fixed-wavelength parameter.

    Rows and columns are the basis modes `modes`. `perturbation_matrix_rad_per_m`
    is complex symmetric, in rad/m per `parameter_unit`, its diagonal each mode's
    dβ/dp. `coefficients` are per `parameter_unit`, row the receiving mode and
    column the differentiated mode; entries on the diagonal and within a group
    are absent: nan there, with `coefficient_resolved` False. `groups` lists
    the modes, by basis index, whose propagation constants lie within
    `gap_rad_per_m` of each other.
    """

    conventions: Mapping[str, str]
    definitions: Mapping[str, str]
    definition: str
    assumption: str
    input_hash: str
    parameter: Parameter
    parameter_unit: str
    gap_rad_per_m: float
    modes: tuple[int, ...]
    perturbation_matrix_rad_per_m: np.ndarray
    coefficients: np.ndarray
    coefficient_resolved: np.ndarray
    groups: tuple[tuple[int, ...], ...]
    partition_m: np.ndarray
    sample_count: int
    quadrature_change_rad_per_m: float
    status: str
    scope: str
    _kind = "basis_local_coupling"

    def to_dict(self) -> dict[str, Any]:
        m, c, ok = self.perturbation_matrix_rad_per_m, self.coefficients, self.coefficient_resolved
        return {
            "schema": "lamina.basis_local_coupling",
            "schema_version": SCHEMA_VERSION,
            "conventions": dict(self.conventions),
            "definitions": dict(self.definitions),
            "definition": self.definition,
            "assumption": self.assumption,
            "input_hash": self.input_hash,
            "parameter": self.parameter.to_dict(),
            "parameter_unit": self.parameter_unit,
            "gap_rad_per_m": self.gap_rad_per_m,
            "modes": list(self.modes),
            "perturbation_matrix_real": m.real.tolist(),
            "perturbation_matrix_imag": m.imag.tolist(),
            "coefficients_real": _optional_rows(c.real, ok),
            "coefficients_imag": _optional_rows(c.imag, ok),
            "groups": [list(g) for g in self.groups],
            "partition_m": self.partition_m.tolist(),
            "sample_count": self.sample_count,
            "quadrature_change_rad_per_m": self.quadrature_change_rad_per_m,
            "status": self.status,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BasisLocalCoupling:
        n = len(d["modes"])
        re = _optional_matrix(d["coefficients_real"]).reshape(n, n)
        im = _optional_matrix(d["coefficients_imag"]).reshape(n, n)
        resolved = np.array(
            [[v is not None for v in row] for row in d["coefficients_real"]], dtype=bool
        ).reshape(n, n)
        return cls(
            MappingProxyType(dict(d["conventions"])),
            MappingProxyType(dict(d["definitions"])),
            d["definition"],
            d["assumption"],
            d["input_hash"],
            Parameter.from_dict(d["parameter"]),
            d["parameter_unit"],
            d["gap_rad_per_m"],
            tuple(d["modes"]),
            _readonly(
                _complex_matrix(d["perturbation_matrix_real"], d["perturbation_matrix_imag"]).reshape(n, n)
            ),
            _readonly(re + 1j * im),
            _readonly(resolved),
            tuple(tuple(g) for g in d["groups"]),
            _readonly(np.asarray(d["partition_m"], dtype=float)),
            d["sample_count"],
            d["quadrature_change_rad_per_m"],
            d["status"],
            d["scope"],
        )


def modal_basis(
    stack: Stack,
    wavelength_m: float,
    family: Literal["TE", "TM", "all"],
    window: BetaWindow | ChartWindow,
    *,
    degeneracy_gap_rad_per_m: float | None = None,
    self_pairing_rtol: float = 1e-8,
    finite_distance_fields: bool = False,
    field_characteristic_limit: float | None = None,
) -> ModalBasis:
    """Every mode of `stack` in `window`: a `BetaWindow` for a stack closed by
    walls or PMLs on both sides, a `ChartWindow` for one with an open side.

    Use family="all" for supported coupled tensors with two lossless isotropic
    open exteriors and an explicit ChartWindow. This path searches the unsplit
    Transfer4 matching characteristic and recovers fields with Scatter4.
    Thick or strongly evanescent windows can remain numerically unresolved.
    Coupled fields use a bilinear basis scale, not physical pole normalisation.
    A coupled postprocessing exception retains accepted roots in `partial_basis`;
    its fields have an arbitrary seed scale. TE/TM scalar paths are unchanged.

    An incomplete basis is a result, not an error: read `status`, `expected`,
    `found` and `unresolved` together; a cell whose PML scale leaves the
    representable range is unresolved with cause "scale". Invalid inputs,
    including a `BetaWindow` on a stack with an open side, a `ChartWindow`
    taller than one period, and a window on which a PML's scale leaves the
    representable range (naming the side and the log-magnitude), raise
    `InvalidInput`; a self-pairing quadrature over its budget or a singular
    open tail raises `IntegrationFailed` and field recovery `FieldsFailed`.
    Set `finite_distance_fields=True` for supported weakly leaky isotropic
    open stacks. This preserves the substrate and returns explicit matching
    evidence in each mode's `field_qualification`; leakage accuracy remains
    unestablished. Strict recovery is the default.
    """
    resolved = ModalBasisInput(
        stack, wavelength_m, family, window, degeneracy_gap_rad_per_m, self_pairing_rtol,
        finite_distance_fields, field_characteristic_limit
    ).resolve()
    try:
        native = _native.modal_basis(resolved.to_json())
    except (FieldsFailed, IntegrationFailed) as error:
        if hasattr(error, "partial_basis"):
            error.partial_basis = PartialModalBasis(resolved, error.partial_basis)
        raise
    basis = ModalBasis.from_dict(json.loads(native.record_json()))
    object.__setattr__(basis, "_native", native)
    return basis


def chart_window_covering(
    stack: Stack,
    wavelength_m: float,
    beta_rect_rad_per_m: tuple[tuple[float, float], tuple[float, float]],
    sheets: tuple[Literal["proper", "improper"] | None, Literal["proper", "improper"] | None],
) -> tuple[ChartWindow, float]:
    """The smallest chart window whose image covers the β rectangle
    `((re_low, re_high), (im_low, im_high))` (rad/m) on `sheets`, one per side
    (left, right), None for a closed side, and the extra area of its β image
    (rad²/m²). A rectangle meeting a stated sheet's cut, where a leaky mode
    would be reached across a branch cut, raises `InvalidInput` naming the
    side. The basis of the window holds every mode in it, each with its sheet.
    """
    (re, im), extra = _native.chart_window_covering(
        _dumps(stack.to_dict()),
        float(wavelength_m),
        [list(_bounds(beta_rect_rad_per_m[0])), list(_bounds(beta_rect_rad_per_m[1]))],
        list(sheets),
    )
    return ChartWindow(tuple(re), tuple(im)), float(extra)


def basis_pairing(
    first: ModalBasis, second: ModalBasis, origins_m: tuple[float, float] = (0.0, 0.0)
) -> BasisPairing:
    """Both pairing matrices between two modal bases at one wavelength.

    `origins_m` places each stack's first interface in a common frame; the
    walls must then coincide in kind and position, and PMLs in start,
    thickness, profile and backing, and an open side must be open in both
    (materials may differ). Beyond the stacks an open side contributes a
    closed-form tail: unconjugated by analytic continuation for guided and
    leaky modes alike; a conjugated entry whose tail diverges is nan with
    cause "unbounded" in `conjugated_absent`.
    Otherwise, or at different wavelengths, `InvalidInput`; a quadrature over
    its budget raises `IntegrationFailed` and field recovery `FieldsFailed`.
    """
    text = _native.basis_pairing(first._solver(), second._solver(), _origins(origins_m))
    return BasisPairing.from_dict(json.loads(text))
