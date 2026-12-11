"""Assess an attenuation component while retaining a counted modal basis."""
import lamina
import numpy as np
wl=1.55e-6
k0=2*np.pi/wl
for thickness,imag in [(.5e-6,(1e-7,1e-3)),(1e-6,(1e-12,1e-6)),(2e-6,(1e-20,1e-10))]:
    stack=lamina.Stack(12.115030377941348,
        [(2.097725277899366,thickness),(12.115030377941348,.22e-6),(2.097725277899366,1e-6)],1.)
    window,_=lamina.chart_window_covering(stack,wl,
        ((2.84*k0,2.86*k0),(imag[0]*k0,imag[1]*k0)),('improper','proper'))
    basis=lamina.modal_basis(stack,wl,'TE',window,finite_distance_fields=True)
    i=next(m.index for m in basis.modes if m.direction=='forward')
    q=basis.beta_accuracy(i,relative_tolerance=.01)
    try:
        component=q.imaginary.require_value()
        print(f'{thickness*1e6:g} micrometres: Im(beta)={component:g} rad/m; estimated resolved')
    except lamina.AccuracyUnavailable:
        print(f'{thickness*1e6:g} micrometres: imaginary beta unresolved; count complete={basis.is_complete}')
