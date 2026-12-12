"""Native harness controls foreign modes; no Rust code runs with DAZ enabled."""
from __future__ import annotations
import concurrent.futures
import ctypes
import json
import platform
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import numpy as np
import pytest
import lamina

pytestmark = pytest.mark.skipif(platform.machine().lower() not in {"x86_64", "amd64"}, reason="published wheel qualification currently targets x86-64")

@pytest.fixture(scope="module")
def controls(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.fail("native floating-environment qualification requires a C compiler")
    directory = tmp_path_factory.mktemp("fp-control")
    library = directory / "control.so"
    subprocess.run([compiler, "-shared", "-fPIC", "-O2", "-fno-fast-math", str(Path(__file__).with_name("native") / "fenv_control.c"), "-o", str(library)], check=True)
    dll = ctypes.CDLL(str(library))
    dll.fenv_get.restype = ctypes.c_uint32
    dll.fenv_set.argtypes = [ctypes.c_uint32]
    dll.unguarded_product.argtypes = [ctypes.c_double, ctypes.c_double]
    dll.unguarded_product.restype = ctypes.c_double
    return dll, library

@pytest.fixture(scope="module")
def physical_case():
    # Metre-scale synthetic geometry gives subnormal H tails before any
    # unrepresentable growing exponential in the retained scalar reference.
    stack = lamina.Stack(1.0, [(4.0, 0.6)], 1.0)
    request = lamina.GuidedRequest(wavelength_m=1.0, family="TE")
    basis = lamina.enumerate_guided_modes(stack, request, strict=True)
    alpha = 2 * np.pi * np.sqrt(basis.modes[0].n_eff.real**2 - 1)
    z = np.array([-708 / alpha, 0.0, 0.6, 0.6 + 708 / alpha])
    electric, magnetic = basis.field_arrays(z, modes=[0])
    tails = np.abs(magnetic[0, [0, -1]])
    assert np.any((tails > 0) & (tails < np.finfo(float).tiny))
    return stack, request, basis, z, electric.tobytes(), magnetic.tobytes()

@pytest.mark.parametrize("mode", [0, 0x8000, 0x40, 0x8040])
def test_public_results_and_restore(controls, physical_case, mode):
    dll, _ = controls
    stack, request, basis, z, expected_e, expected_h = physical_case
    original = dll.fenv_get()
    saved = 0x1FA1 | mode
    try:
        dll.fenv_set(saved)
        e, h = basis.field_arrays(z, modes=[0])
        assert dll.fenv_get() == saved
        assert (e.tobytes(), h.tobytes()) == (expected_e, expected_h)
        other = lamina.enumerate_guided_modes(stack, request, strict=True)
        assert dll.fenv_get() == saved
        assert other.to_json() == basis.to_json()
        assert dll.fenv_get() == saved
        with pytest.raises(lamina.SchemaError):
            lamina._native.canonical_json("unknown", "{}")
        assert dll.fenv_get() == saved
    finally:
        dll.fenv_set(original)

@pytest.mark.parametrize("mode", [0, 0x8000, 0x40, 0x8040])
def test_native_negative_controls_and_nested_calls(controls, mode):
    dll, _ = controls
    original = dll.fenv_get()
    normal = float.fromhex("0x1p-1022")
    subnormal = float.fromhex("0x1p-1023")
    expected_out = struct.pack("d", float.fromhex("0x1p-1024"))
    expected_in = struct.pack("d", normal)
    try:
        saved = 0x1FA1 | mode
        dll.fenv_set(saved)
        raw_out = struct.pack("d", dll.unguarded_product(normal, 0.25))
        dll.fenv_set(saved)
        raw_in = struct.pack("d", dll.unguarded_product(subnormal, 2.0))
        assert (raw_out != expected_out) == bool(mode & 0x8000)
        assert (raw_in != expected_in) == bool(mode & 0x40)
        dll.fenv_set(saved)
        actual = lamina._native._with_ieee(dll.unguarded_product, (normal, 0.25), None)
        assert dll.fenv_get() == saved
        assert struct.pack("d", actual) == expected_out
        # struct.pack above is caller-side floating work and can set the
        # denormal status flag. Start the next independent scope explicitly.
        dll.fenv_set(saved)
        actual = lamina._native._with_ieee(dll.unguarded_product, (subnormal, 2.0), None)
        assert dll.fenv_get() == saved
        assert struct.pack("d", actual) == expected_in
        def poisons_then_returns():
            dll.fenv_set(0x9FC0)
            return 7
        assert lamina._native._with_ieee(poisons_then_returns, (), None) == 7
        assert dll.fenv_get() == saved
        def poisons_then_raises():
            dll.fenv_set(0x9FC0)
            raise ValueError("controlled callback failure")
        with pytest.raises(ValueError, match="controlled callback"):
            lamina._native._with_ieee(poisons_then_raises, (), None)
        assert dll.fenv_get() == saved
    finally:
        dll.fenv_set(original)

def test_worker_local_state(controls, physical_case):
    dll, _ = controls
    stack, request, _, z, expected_e, expected_h = physical_case
    def work(mode):
        original = dll.fenv_get()
        saved = 0x1FA1 | mode
        dll.fenv_set(saved)
        try:
            basis = lamina.enumerate_guided_modes(stack, request, strict=True)
            restored = dll.fenv_get() == saved
            e, h = basis.field_arrays(z, modes=[0])
            return restored and dll.fenv_get() == saved and (e.tobytes(), h.tobytes()) == (expected_e, expected_h)
        finally:
            dll.fenv_set(original)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(work, [0, 0x8000, 0x40, 0x8040] * 4))

@pytest.mark.parametrize("mode", [0, 0x8000, 0x40, 0x8040])
def test_import_preserves_control_mode(controls, mode):
    _, library = controls
    code = '''import ctypes,sys
c=ctypes.CDLL(sys.argv[1]);c.fenv_get.restype=ctypes.c_uint32;c.fenv_set.argtypes=[ctypes.c_uint32]
original=c.fenv_get();saved=0x1f80|int(sys.argv[2]);c.fenv_set(saved)
try:
 import lamina
 assert c.fenv_get() & ~0x3f == saved
finally:c.fenv_set(original)
'''
    # Python's import machinery can set status flags outside the numerical
    # boundary. Here test controls; individual calls above test full MXCSR.
    subprocess.run([sys.executable, "-c", code, str(library), str(mode)], check=True)


def test_public_projection_restores_ieee_after_each_foreign_callback(controls):
    dll, _ = controls
    stack = lamina.Stack(1., [(4., .6e-6)], 1.)
    basis = lamina.enumerate_guided_modes(stack, lamina.GuidedRequest(wavelength_m=1e-6, family='TE'), strict=True)
    fields = (np.array([0., 1., 0.], complex), np.array([0., 0., 1./376.730313412], complex))
    expected = basis.project_field(lambda z, side: fields, (0., .6e-6)).to_json()
    original = dll.fenv_get()
    calls = []
    def foreign(z, side):
        assert dll.fenv_get() & 0xFFC0 == 0x1F80
        calls.append((z, side))
        dll.fenv_set(0x9FC0)
        return fields
    try:
        saved = 0x9FE1
        dll.fenv_set(saved)
        actual = basis.project_field(foreign, (0., .6e-6))
        assert dll.fenv_get() == saved
        assert actual.to_json() == expected
        assert dll.fenv_get() == saved
        assert len(calls) > 1
    finally:
        dll.fenv_set(original)


@pytest.mark.parametrize('mode', [0, 0x8000, 0x40, 0x8040])
def test_new_coupled_basis_runs_inside_ieee_boundary(controls, mode):
    from test_coupled_complex_basis import fixture
    dll, _ = controls
    stack, window = fixture()
    expected = lamina.modal_basis(stack, 1.5e-6, 'all', window)
    z = np.linspace(-.1e-6, .4e-6, 9)
    reference = expected.field_arrays(z)
    original = dll.fenv_get()
    try:
        saved = 0x1FA1 | mode
        dll.fenv_set(saved)
        basis = lamina.modal_basis(stack, 1.5e-6, 'all', window)
        assert dll.fenv_get() == saved
        assert basis.to_json() == expected.to_json()
        assert dll.fenv_get() == saved
        actual = basis.field_arrays(z)
        assert dll.fenv_get() == saved
        assert tuple(a.tobytes() for a in actual) == tuple(a.tobytes() for a in reference)
    finally:
        dll.fenv_set(original)

@pytest.mark.parametrize("mode", [0, 0x8000, 0x40, 0x8040])
def test_beta_accuracy_restores_controls_on_result_and_failure(controls, mode):
    from test_beta_accuracy import solve
    basis = solve(2e-6, (1e-20, 1e-10))
    expected = basis.beta_accuracy(0).to_json()
    dll, _ = controls
    original = dll.fenv_get()
    saved = 0x1FA1 | mode
    try:
        dll.fenv_set(saved)
        q = basis.beta_accuracy(0)
        assert dll.fenv_get() == saved
        actual = q.to_json()
        assert dll.fenv_get() == saved
        assert actual == expected
        with pytest.raises(lamina.AccuracyUnavailable):
            q.imaginary.require_value()
        assert dll.fenv_get() == saved
        with pytest.raises(lamina.InvalidInput):
            basis.beta_accuracy(0, relative_tolerance=-1.)
        assert dll.fenv_get() == saved
    finally:
        dll.fenv_set(original)

@pytest.mark.parametrize("mode",[0,0x8000,0x40,0x8040])
def test_physical_beta_finishing_restores_caller_controls(controls,mode):
    from test_beta_accuracy import solve
    dll,_=controls
    b=solve(2e-6,(1e-20,1e-10))
    expected=b.refine_beta(0).to_json()
    original=dll.fenv_get()
    try:
        saved=0x1FA1|mode
        dll.fenv_set(saved)
        assert b.refine_beta(0).to_json()==expected
        assert dll.fenv_get()==saved
        with pytest.raises(lamina.InvalidInput):b.refine_beta(0,max_updates=0)
        assert dll.fenv_get()==saved
        with pytest.raises(lamina.RefinementFailed):b.refine_beta(0,matching_z_m=-1.)
        assert dll.fenv_get()==saved
    finally:dll.fenv_set(original)
