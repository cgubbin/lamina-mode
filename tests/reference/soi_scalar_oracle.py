"""Independent scalar Maxwell oracle; research only, mpmath==1.3.0.

exp(i beta x-i omega t); z increases from Si substrate through oxide buffer
and Si core to the oxide upper exterior. TE scalar phi=Ey, p=mu=1;
TM scalar phi=Z0*Hy, p=epsilon. State=(phi, phi'/(p*k0)).
All arithmetic below is independent of Lamina's scattering/jet algorithms.
"""
import argparse,cmath,json,math,re,time
from pathlib import Path
import mpmath as mp

HERE=Path(__file__).resolve().parent
DPS_LEVELS=(50,80,120)

def parse_cases(path):
    rows=json.loads(Path(path).read_text());out=[]
    for row in rows:
        e=row.get('error','')
        def pair(pattern):
            m=re.search(pattern+r' Complex \{ re: ([^,]+), im: ([^}]+) \}',e)
            return complex(float(m[1]),float(m[2])) if m else None
        beta=pair('coordinate:')
        sigbeta=pair('k_parallel:')
        z=pair('z:')
        k0=pair('k0:')
        if beta is None:
            beta=complex(row['beta'][0])/100;sigbeta=beta
        if k0 is None:k0=complex(math.tau/row['wavelength_m']*.01,0)
        out.append(dict(key=f"{row['family']}-{row['frequency_factor']}",family=row['family'],factor=row['frequency_factor'],wavelength_m=row['wavelength_m'],k0_cm=k0.real,beta_point_cm=[beta.real,beta.imag],beta_signature_cm=[sigbeta.real,sigbeta.imag],z=[z.real,z.imag] if z else None,published_status=row['status'],beta_source_kind='retained_exception' if e else 'public_SI_roundtrip_no_retained_signature'))
    return out

def mc(v):return mp.mpc(mp.mpf(v[0]),mp.mpf(v[1]))
def ctext(z):return [mp.nstr(mp.re(z),mp.mp.dps),mp.nstr(mp.im(z),mp.mp.dps)]
def ftext(x):return mp.nstr(x,mp.mp.dps)
def decode(z):return mp.mpc(*z)

def setup(case):
    # Exact binary numbers entering the pinned core, not rounded decimal material models.
    if case.get('input_model')=='nominal_decimal':
        k0=2*mp.pi/(mp.mpf('1.55e-6')/mp.mpf(str(case['factor']))*100)
        eps=[mp.mpf('3.476')**2,mp.mpf('1.444')**2,mp.mpf('3.476')**2,mp.mpf('1.444')**2]
        widths=[mp.mpf('.000149'),mp.mpf('.000022')]
        p=[mp.mpf(1)]*4 if case['family']=='TE' else eps
        return k0,eps,p,widths
    k0=mp.mpf(case['k0_cm'])
    eps=[mp.mpf(3.476**2),mp.mpf(1.444**2),mp.mpf(3.476**2),mp.mpf(1.444**2)]
    widths=[mp.mpf(.000149),mp.mpf(.000022)] # cm, as retained by core
    p=[mp.mpf(1)]*4 if case['family']=='TE' else eps
    return k0,eps,p,widths

def waves(n,case,flip_left=False,flip_right=False):
    k0,eps,p,widths=setup(case)
    # Analytic local continuation from real beta between oxide and Si light lines:
    # Si outgoing substrate: Re(kappa_L)>0. Oxide upper: Im(kappa_R)>0.
    k=[k0*mp.sqrt(eps[0]-n*n),1j*k0*mp.sqrt(n*n-eps[1]),k0*mp.sqrt(eps[2]-n*n),1j*k0*mp.sqrt(n*n-eps[3])]
    if case.get('exterior_kappa_override'):
        k[0]=mc(case['exterior_kappa_override'][0]);k[3]=mc(case['exterior_kappa_override'][1])
    if flip_left:k[0]=-k[0]
    if flip_right:k[3]=-k[3]
    y=[ki/(pi*k0) for ki,pi in zip(k,p)]
    return k0,eps,p,widths,k,y

def propagate(state,k,y,d):
    c=mp.cos(k*d);s=mp.sin(k*d)
    return [c*state[0]+s/y*state[1],-y*s*state[0]+c*state[1]]

def secular(n,case,flip_left=False,flip_right=False):
    _,_,_,widths,k,y=waves(n,case,flip_left,flip_right)
    q=[mp.mpc(1),1j*y[3]]
    for j in [2,1]:q=propagate(q,k[j],y[j],-widths[j-1])
    return q[1]+1j*y[0]*q[0]

def mode(n,case,flip_left=False,flip_right=False):
    k0,eps,p,widths,k,y=waves(n,case,flip_left,flip_right)
    q=[mp.mpc(1),1j*y[3]];boundaries=[None,None,q]
    # Independently reconstruct with exponentials and admittance wave matching,
    # rather than reusing sin/cos propagation from the root equation.
    coeff={}
    for j in [2,1]:
        ar=(q[0]+q[1]/(1j*y[j]))/2;br=(q[0]-q[1]/(1j*y[j]))/2
        a=ar*mp.exp(-1j*k[j]*widths[j-1]);b=br*mp.exp(1j*k[j]*widths[j-1]);coeff[j]=(a,b)
        q=[a+b,1j*y[j]*(a-b)];boundaries[j-1]=q
    left=boundaries[0];res=left[1]+1j*y[0]*left[0]
    scale=abs(left[1])+abs(y[0]*left[0])
    # Common right scalar-amplitude gauge, all exterior and interface states.
    def field(j,x):
        a,b=coeff[j];u=a*mp.exp(1j*k[j]*x);v=b*mp.exp(-1j*k[j]*x)
        return [u+v,1j*y[j]*(u-v)]
    interfaces=[([left[0],-1j*y[0]*left[0]],field(1,0)),(field(1,widths[0]),field(2,0)),(field(2,widths[1]),[mp.mpc(1),1j*y[3]])]
    samples=[];sample_regions=[]
    # Finite exterior points; growing tails intentionally not clamped/integrated.
    for x in [-mp.mpf('.00005'),0]:
        v=left[0]*mp.exp(-1j*k[0]*x);samples.append([v,-1j*y[0]*v]);sample_regions.append(0)
    for j in [1,2]:
        for fraction in [0,mp.mpf('.25'),mp.mpf('.5'),mp.mpf('.75'),1]:samples.append(field(j,widths[j-1]*fraction));sample_regions.append(j)
    for x in [0,mp.mpf('.00005')]:
        v=mp.exp(1j*k[3]*x);samples.append([v,1j*y[3]*v]);sample_regions.append(3)
    # Scale using phi and dimensionless derivative. This is not an SI E/H norm.
    global_scale=max(abs(v) for s in samples for v in s)
    jumps=[max(abs(a-b) for a,b in zip(l,r)) for l,r in interfaces]
    # Full six field components under the declared convention, h=Z0 H.
    # TE (0,phi,0,+i*w,0,+n*phi); TM (-i*w,0,-n*phi/eps,0,phi,0).
    six=[]
    for j,(phi,w) in zip(sample_regions,samples):
        six.append([mp.mpc(0),phi,mp.mpc(0),1j*w,mp.mpc(0),n*phi] if case["family"]=="TE" else [-1j*w,mp.mpc(0),-n*phi/eps[j],mp.mpc(0),phi,mp.mpc(0)])
    return {'kappa_cm':[ctext(v) for v in k],'left_phi':ctext(left[0]),'left_dimensionless_derivative':ctext(left[1]),'outgoing_absolute_residual':ftext(abs(res)),'outgoing_complex_residual':ctext(res),'local_seed_denominator':ftext(scale),'outgoing_local_relative_defect':ftext(abs(res)/scale),'global_state_scale':ftext(global_scale),'outgoing_global_relative_residual':ftext(abs(res)/global_scale),'interface_absolute_jumps':[ftext(v) for v in jumps],'interface_global_relative_jumps':[ftext(v/global_scale) for v in jumps],'sample_states':[[ctext(v) for v in s] for s in samples],'sample_regions':sample_regions,'sample_six_fields':[[ctext(v) for v in s] for s in six]}

def solve_case(case,dps):
    mp.mp.dps=dps;k0,*_=setup(case);n0=mc(case['beta_signature_cm'])/k0
    start=time.perf_counter()
    n=mp.findroot(lambda v:secular(v,case),(n0,n0+mp.mpc('1e-8','1e-9')),tol=mp.mpf(10)**(-dps+12),maxsteps=100)
    m=mode(n,case)
    return {'precision_dps':dps,'beta_rad_per_m':ctext(n*k0*100),'neff':ctext(n),'secular_absolute':ftext(abs(secular(n,case))),'fields':m,'seconds':time.perf_counter()-start}

def main():
    p=argparse.ArgumentParser();p.add_argument('--results',default=str(HERE/'results.json'));p.add_argument('--output',default=str(HERE/'oracle.json'));a=p.parse_args()
    records=[]
    for case in parse_cases(a.results):
        solutions=[solve_case(case,dps) for dps in DPS_LEVELS]
        mp.mp.dps=120;k0,*_=setup(case);root=decode(solutions[-1]['neff']);exact_beta=decode(solutions[-1]['beta_rad_per_m'])
        compare={}
        for name,coordinate in [('accepted_point',case['beta_point_cm']),('signature_point',case['beta_signature_cm']),('rounded_oracle',[float(exact_beta.real/100),float(exact_beta.imag/100)])]:
            beta=mc(coordinate);error=beta*100-exact_beta
            compare[name]={'beta_rad_per_m':ctext(beta*100),'real_beta_error_rad_per_m':ftext(error.real),'imag_beta_error_rad_per_m':ftext(error.imag),'relative_leakage_error':ftext(abs(error.imag/exact_beta.imag)),'fields':mode(beta/k0,case)}
        controls={}
        for name,fl,fr,n in [('wrong_left_sheet',True,False,root),('wrong_right_sheet',False,True,root),('off_root',False,False,root+mp.mpf('1e-6'))]:
            controls[name]={'fields':mode(n,case,fl,fr),'secular_absolute':ftext(abs(secular(n,case,fl,fr)))}
        precisions=[]
        for low,high in zip(solutions[:-1],solutions[1:]):
            delta=decode(low['beta_rad_per_m'])-decode(high['beta_rad_per_m']);precisions.append({'dps_pair':[low['precision_dps'],high['precision_dps']],'real_change_rad_per_m':ftext(abs(delta.real)),'imag_change_rad_per_m':ftext(abs(delta.imag))})
        records.append({'case':case,'solutions':solutions,'precision_changes':precisions,'comparison':compare,'negative_controls':controls})
        Path(a.output).write_text(json.dumps({'mpmath_version':mp.__version__,'convention':'exp(i beta x-i omega t); right scalar amplitude=1','input_policy':'exact binary core tuple: k0_cm, constitutive eps and cm thickness','cases':records},indent=2)+'\n')
        print(case['key'],'beta',*[mp.nstr(v,18) for v in [exact_beta.real,exact_beta.imag]],'local defects',[(name,mp.nstr(decode(v['fields']['outgoing_complex_residual']),5),v['fields']['outgoing_local_relative_defect'][:12]) for name,v in compare.items()],flush=True)
if __name__=='__main__':main()
