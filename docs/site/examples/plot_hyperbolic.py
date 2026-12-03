"""Independent Maxwell matching check and plots for the rotated hBN example."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.linalg import expm,svdvals
from scipy.optimize import root
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def epsilon(theta):
    nu=1501.
    ordinary=4.87*(1+(1610.**2-1370.**2)/(1370.**2-nu**2))
    extraordinary=2.95*(1+(830.**2-780.**2)/(780.**2-nu**2))
    axis=np.array([math.sin(theta)/math.sqrt(2),math.sin(theta)/math.sqrt(2),math.cos(theta)])
    return ordinary*np.eye(3)+(extraordinary-ordinary)*np.outer(axis,axis)


def generator(n,theta):
    # Independent state (Ex,Ey,Z0Hx,Z0Hy); eliminate Ez from Maxwell's z equation.
    e=epsilon(theta);b=n;z=e[2,2]
    operator=np.array([
        [-b*e[2,0]/z,-b*e[2,1]/z,0,1-b*b/z],
        [0,0,-1,0],
        [-e[1,0]+e[1,2]*e[2,0]/z,b*b-e[1,1]+e[1,2]*e[2,1]/z,0,e[1,2]*b/z],
        [e[0,0]-e[0,2]*e[2,0]/z,e[0,1]-e[0,2]*e[2,1]/z,0,-e[0,2]*b/z]],dtype=complex)
    return operator


def matching(n,theta):
    propagator=expm(1j*2*math.pi*1501.*100*100e-9*generator(n,theta))
    q=1j*np.sqrt(n*n-1+0j)
    left_te=np.array([0,1,q,0]);left_tm=np.array([-q,0,0,1])
    right_te=np.array([0,1,-q,0]);right_tm=np.array([q,0,0,1])
    matrix=np.column_stack([propagator@left_te,propagator@left_tm,-right_te,-right_tm])
    return matrix/np.linalg.norm(matrix,axis=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    parser.add_argument("--output-dir",type=Path,default=Path("results"))
    a=parser.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    d=np.genfromtxt(a.results/"rotated-hyperbolic.csv",delimiter=",",names=True)
    checks=[]
    for row in d:
        theta=float(row['theta_deg'])*math.pi/180
        n=float(row['n_eff'])
        def f(x):
            v=np.linalg.det(matching(x[0]+1j*x[1],theta))
            return [v.real,v.imag]
        independent=root(f,[n*1.01,0.],tol=1e-10)
        value=independent.x[0]+1j*independent.x[1]
        residual=svdvals(matching(n,theta));defect=float(residual[-1]/residual[0])
        error=float(abs(value-n)/n)
        assert defect<1e-8 and error<1e-7
        control=svdvals(matching(n*1.01,theta))
        assert control[-1]/control[0]>max(100*defect,1e-7)
        eigen=np.linalg.eigvalsh(epsilon(theta))
        assert eigen[0]<0 and eigen[-1]>0 and abs(epsilon(theta)[2,2])>.1
        checks.append({'theta_deg':float(row['theta_deg']),'relative_beta_error':error,
                       'relative_matching_singular_value':defect,'tensor_eigenvalues':eigen.tolist()})
    fields=np.genfromtxt(a.results/"rotated-hyperbolic-fields.csv",delimiter=",",names=True)
    row=d[d['theta_deg']==12][0]
    n=float(row['n_eff']);theta=12*math.pi/180;e=epsilon(theta)
    names=['Ex','Ey','Ez','Hx_scaled','Hy_scaled','Hz_scaled']
    actual=np.column_stack([fields[x+'_re']+1j*fields[x+'_im'] for x in names])
    state0=actual[0,[0,1,3,4]]
    predicted=[]
    for z_nm in fields['z_nm']:
        v=expm(1j*2*math.pi*1501.*100*float(z_nm)*1e-9*generator(n,theta))@state0
        ez=-(n*v[3]+e[2,0]*v[0]+e[2,1]*v[1])/e[2,2]
        predicted.append([v[0],v[1],ez,v[2],v[3],n*v[1]])
    predicted=np.asarray(predicted)
    component_errors=np.max(abs(actual-predicted),axis=0)/np.max(abs(actual),axis=0)
    assert np.max(component_errors)<1e-6
    q=1j*np.sqrt(n*n-1)
    boundary_defect=max(abs(state0[2]-q*state0[1]),abs(state0[0]+q*state0[3]))/np.max(abs(state0))
    assert boundary_defect<1e-8
    checks.append({'field_theta_deg':12,'component_relative_maxwell_errors':component_errors.tolist(),
                   'left_outgoing_boundary_defect':float(boundary_defect)})
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    ax[0].plot(d['theta_deg'],d['n_eff'],'o-',color='#006c67')
    ax[0].set(xlabel='Optic-axis tilt (degrees)',ylabel='Effective index',title='100 nm hBN, 1501 cm⁻¹')
    for names,a_plot in [(('Ex','Ey','Ez'),ax[1]),(('Hx_scaled','Hy_scaled','Hz_scaled'),ax[2])]:
        arrays=[abs(fields[x+'_re']+1j*fields[x+'_im']) for x in names]
        scale=max(x.max() for x in arrays)
        for label,value in zip(names,arrays):
            if a_plot is ax[1]:a_plot.semilogy(fields['z_nm'],np.maximum(value/scale,1e-12),label=label.replace('_scaled',''))
            else:a_plot.plot(fields['z_nm'],value/scale,label=label.replace('_scaled',''))
        a_plot.set(xlabel='Normal position z (nm)',ylabel='Relative component magnitude')
        a_plot.legend()
    ax[1].set_title('Hybrid electric field, tilt 12°');ax[2].set_title('Hybrid magnetic field, tilt 12°')
    fig.savefig(a.output_dir/'rotated-hyperbolic.png',dpi=180)
    (a.output_dir/'rotated-hyperbolic-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    print('Independent Maxwell matching checks:',len(checks),'max relative root error',max(x['relative_beta_error'] for x in checks if 'relative_beta_error' in x))

if __name__=='__main__':main()
