"""Continuous tensor-basis forms against independent Gaussian/tail integration."""
import time
import numpy as np
import pytest
import lamina

WL=1.55e-6
K0=2*np.pi/WL
D=.6e-6
EXT=1.444**2
Z0=376.730313412
EPS0=8.8541878188e-12


def tensor(loss, full):
    c,s=np.cos(np.pi/6),np.sin(np.pi/6)
    rz=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    c,s=np.cos(.31 if full else 0.),np.sin(.31 if full else 0.)
    rx=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    r=rx@rz
    eps=r@np.diag([2.138**2,2.211**2,(2.18 if full else 2.211)**2])@r.T+1j*loss*np.eye(3)
    if full:
        assert abs(eps[0,2])>.01 and abs(eps[1,2])>.01
    return eps


@pytest.fixture(scope='module',params=[(0.,False),(.001,False),(0.,True),(.001,True)])
def problem(request):
    loss,full=request.param
    eps=tensor(loss,full)
    stack=lamina.Stack(EXT,[(lamina.TensorMaterial(eps),D)],EXT)
    window,_=lamina.chart_window_covering(stack,WL,
        ((1.444*K0*(1+1e-4),2.211*K0),(-.05*K0,.05*K0)),('proper','proper'))
    basis=lamina.modal_basis(stack,WL,'all',window)
    assert len(basis.modes)>=2 and basis.is_complete
    return basis,eps


def forms(eps):
    specs=[];weights=[]
    for axis in range(6):
        w=np.zeros((6,6),complex);w[axis,axis]=1
        specs.append(dict(form='custom',weight=w,conjugate=True))
        weights.append(([w]*3,True,1.))
    w=np.zeros((6,6),complex);w[0,1]=.3+.2j;w[2,2]=1;w[3,5]=-.4j
    for conjugate in [True,False]:
        specs.append(dict(form='custom',weight=w,conjugate=conjugate))
        weights.append(([w]*3,conjugate,1.))
    flux=np.zeros((6,6),complex);flux[5,1]=1;flux[4,2]=-1
    cross=flux.T
    specs.extend(['power_flux','cross','electric_energy','magnetic_energy'])
    electric=[];magnetic=[]
    for e in [EXT*np.eye(3),eps,EXT*np.eye(3)]:
        we=np.zeros((6,6),complex);we[:3,:3]=e;electric.append(we)
        wm=np.zeros((6,6),complex);wm[3:,3:]=np.eye(3);magnetic.append(wm)
    weights.extend([([flux]*3,True,.5/Z0),([cross]*3,False,.5/Z0),
        (electric,True,.25*EPS0),(magnetic,True,.25*EPS0)])
    return specs,weights


def independent(basis,indices,weights,n):
    x,w=np.polynomial.legendre.leggauss(n)
    e,h=basis.field_arrays((x+1)*D/2,modes=indices)
    f=np.concatenate([e,Z0*h],axis=-1)
    beta=np.array([basis.modes[i].beta_rad_per_m for i in indices])
    kappa=np.sqrt(EXT*K0*K0-beta*beta+0j)
    kappa=np.where(kappa.imag<0,-kappa,kappa)
    assert np.all(kappa.imag>0)
    offset=.25/K0
    e,h=basis.field_arrays([-offset,D+offset],modes=indices)
    edge=np.concatenate([e,Z0*h],axis=-1)*np.exp(-1j*kappa[:,None,None]*offset)
    result=[];scales=[]
    for region_weights,conjugate,factor in weights:
        a=f[0].conj()if conjugate else f[0]
        middle=D/2*np.dot(w,np.einsum('nr,rs,ns->n',a,region_weights[1],f[1]))
        delta=kappa[1]-kappa[0].conjugate()if conjugate else kappa[1]+kappa[0]
        tails=[]
        for side,region in [(0,0),(1,2)]:
            a=edge[0,side].conj()if conjugate else edge[0,side]
            tails.append(1j*(a@region_weights[region]@edge[1,side])/delta)
        result.append(np.array([tails[0],middle,tails[1]])*factor)
        length=D+1/min(kappa.imag)
        amplitude=max(np.max(abs(f[0])),np.max(abs(edge[0])))*max(np.max(abs(f[1])),np.max(abs(edge[1])))
        scales.append(length*amplitude*max(np.linalg.norm(v,2)for v in region_weights)*abs(factor))
    return np.array(result),np.array(scales)


@pytest.mark.parametrize('pair',['self','cross','weak'])
def test_full_vector_forms_include_convergent_exterior_tails(problem,pair):
    b,eps=problem
    indices={'self':[0,0],'cross':[0,1],'weak':[len(b.modes)-1]*2}[pair]
    specs,weights=forms(eps)
    started=time.perf_counter();closed=b.field_integrals(*indices,forms=specs)
    closed_time=time.perf_counter()-started
    started=time.perf_counter();coarse,scales=independent(b,indices,weights,32)
    fine,_=independent(b,indices,weights,64)
    sampled_time=time.perf_counter()-started
    budget=1e-10*scales[:,None]+1e-6*np.max(abs(fine),axis=1)[:,None]
    assert np.all(abs(fine-coarse)<=budget),np.max(abs(fine-coarse)/budget)
    assert np.all(abs(closed.values-fine)<=budget),np.max(abs(closed.values-fine)/budget)
    assert closed.values.shape==(12,3)
    assert closed.boundaries_m==pytest.approx([0.,D])
    if pair=='cross' and abs(eps[0,2])>.01:
        assert abs(closed.values[9].sum())>1e-6 # no spurious bilinear orthogonalisation
    if pair=='weak':
        tails=closed.values[:3,[0,2]].real.sum()
        total=closed.values[:3].real.sum()
        assert tails>.02*total # finite-window omission is a meaningful negative control
    if pair=='cross' and not np.any(eps.imag):
        # Lossless guided fields use a different physical power/phase scale.
        # Calibrate only a common complex amplitude, then check every vector
        # sample and apply the appropriate Hermitian/bilinear covariance.
        guided=lamina.enumerate_guided_modes(
            lamina.Stack(EXT,[(lamina.TensorMaterial(eps),D)],EXT),
            lamina.GuidedRequest(wavelength_m=WL,family='all'),strict=True)
        z=D*np.array([.13,.43,.83])
        eb,hb=b.field_arrays(z,modes=indices)
        eg,hg=guided.field_arrays(z,modes=indices)
        fb=np.concatenate([eb,Z0*hb],axis=-1)
        fg=np.concatenate([eg,Z0*hg],axis=-1)
        ratios=[]
        for a,c in zip(fb,fg):
            index=np.unravel_index(np.argmax(abs(a)),a.shape)
            ratio=c[index]/a[index];ratios.append(ratio)
            np.testing.assert_allclose(c,ratio*a,rtol=1e-8,atol=1e-10*np.max(abs(c)))
        other=guided.field_integrals(*indices,forms=specs)
        factors=np.array([(ratios[0].conjugate() if conjugate else ratios[0])*ratios[1]
            for _,conjugate,_ in weights])
        expected=closed.values*factors[:,None]
        budget=1e-10*scales[:,None]*abs(factors[:,None])+1e-9*np.max(abs(other.values),axis=1)[:,None]
        assert np.all(abs(other.values-expected)<=budget)
    print(dict(pair=pair,closed_seconds=closed_time,sampled_seconds=sampled_time,
        maximum_scaled_error=float(np.max(abs(closed.values-fine)/np.maximum(scales[:,None],np.finfo(float).tiny)))))


def test_isotropic_all_channel_reduces_to_the_existing_scalar_forms():
    stack=lamina.Stack(EXT,[(4.,D)],EXT)
    window,_=lamina.chart_window_covering(stack,WL,
        ((1.444*K0*(1+1e-4),2.1*K0),(-.03*K0,.03*K0)),('proper','proper'))
    combined=lamina.modal_basis(stack,WL,'all',window)
    for family in ['TE','TM']:
        scalar=lamina.modal_basis(stack,WL,family,window)
        for mode in scalar.modes:
            match=min(combined.modes,key=lambda m:abs(m.beta_rad_per_m-mode.beta_rad_per_m))
            assert abs(match.beta_rad_per_m-mode.beta_rad_per_m)<1e-8*K0
            forms=['cross','power_flux','electric_energy','magnetic_energy']
            a=combined.field_integrals(match.index,forms=forms).values
            b=scalar.field_integrals(mode.index,forms=forms).values
            budget=1e-9*abs(b)+1e-10*np.max(abs(b),axis=1)[:,None]
            assert np.all(abs(a-b)<=budget),np.max(abs(a-b)/budget)
