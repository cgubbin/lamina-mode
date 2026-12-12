"""Explicit refinement when a small imaginary propagation constant matters."""
import numpy as np
import lamina

wavelength=1.55e-6
k=2*np.pi/wavelength
for buffer_m,imaginary_window in [(0.5e-6,(1e-7,1e-3)),(1e-6,(1e-12,1e-6)),
                                 (2e-6,(1e-20,1e-10)),(2e-6,(1e-16,1e-6))]:
    stack=lamina.Stack(12.115030377941348,[(2.097725277899366,buffer_m),
        (12.115030377941348,.22e-6),(2.097725277899366,1e-6)],1.)
    window,_=lamina.chart_window_covering(stack,wavelength,
        ((2.84*k,2.86*k),(imaginary_window[0]*k,imaginary_window[1]*k)),("improper","proper"))
    basis=lamina.modal_basis(stack,wavelength,"TE",window,finite_distance_fields=True)
    i=next(m.index for m in basis.modes if m.direction=="forward")
    original=basis.to_json()
    finished=basis.refine_beta(i)
    print(f"buffer={buffer_m*1e6:g} um: native Im(n)={finished.original_n_eff.imag:.8g}, "
          f"finished={finished.n_eff.imag:.16g}, "
          f"indicator={finished.imaginary.relative_error_indicator:.3g}")
    assert basis.to_json()==original
    assert finished.imaginary.require_value()==finished.beta_rad_per_m.imag
