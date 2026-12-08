# lamina-mode

Planar modes, fields and sensitivities for computational photonics.

[User guide](https://cgubbin.github.io/lamina-mode/packages/mode/) · [Examples](https://cgubbin.github.io/lamina-mode/showcase/) · [Rust API](https://docs.rs/lamina-mode/0.3.0/lamina_mode/)

Find guided and complex modes, reconstruct modal fields, evaluate sensitivities and work with modal bases and continuation. Spectral searches retain numerical evidence and explicit failure semantics.

## Python

```sh
python -m pip install lamina-py==0.3.0
```

```python
import lamina

stack = lamina.Stack(
    left=1.0,
    layers=[lamina.Layer.from_index(2.0, 300e-9)],
    right=1.0,
)
request = lamina.GuidedRequest(wavelength_m=1.55e-6, family="TE")
basis = lamina.enumerate_guided_modes(stack, request, strict=True)
print(f"Effective index: {basis.n_eff[0].real:.8f}")
slope = basis.n_eff_sensitivity(0, lamina.Parameter.thickness(0))
print(f"Thickness sensitivity: {slope.real * 1e-9:.8f} per nm")
```

The effective index is approximately 1.55875019; the thickness sensitivity is 0.00141365 per nm. Inputs are in metres.

## Rust

Add `lamina-mode = "=0.3.0"` to Cargo dependencies. Rust 1.94 or newer is required. See the Rust API for detailed problem, chart, basis and field interfaces.

## License

MIT OR Apache-2.0; see the repository license files.

### Weakly leaky substrate modes

Keep the full physical substrate when recovering finite-distance fields. For
supported lossless isotropic open stacks, opt in with
`FieldRecoverySettings { policy: FieldRecoveryPolicy::FiniteDistance, ..Default::default() }`.
The result retains separate matching and strict-boundary evidence; it does not
certify the relative accuracy of a very small leakage rate. See
[the mathematical contract and Python workflow](docs/finite-distance-fields.md)
and the executable `lamina-py/examples/weakly_leaky_soi.py`. Strict recovery is unchanged.
