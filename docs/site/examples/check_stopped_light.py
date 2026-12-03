"""Independent even-TM film equation and its beta derivative locate the hBN fold."""
import argparse,json,math
from pathlib import Path
import numpy as np
from scipy.optimize import root


def equations(x):
    nu,beta=x
    e=4.87*(1+(1610.**2-1370.**2)/(1370.**2-nu**2))
    ez=2.95*(1+(830.**2-780.**2)/(780.**2-nu**2))
    k=2*math.pi*nu*1e-4  # per micrometre
    q=math.sqrt(e*k*k-e/ez*beta*beta)
    alpha=math.sqrt(beta*beta-k*k)
    phase=q*.1/2
    f=q/e*math.tan(phase)-alpha
    dq=-e/ez*beta/q
    db=dq/e*(math.tan(phase)+phase/math.cos(phase)**2)-beta/alpha
    return np.array([f,db])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('fold_json',type=Path)
    p.add_argument('--output',type=Path,default=Path('fold-independent.json'))
    args=p.parse_args()
    independent=root(equations,[829.05,.70],tol=1e-10)
    assert independent.success and max(abs(equations(independent.x)))<1e-8
    data=json.loads(args.fold_json.read_text())
    errors=[abs(independent.x[0]-data['fold_wavenumber_per_cm']),
            abs(independent.x[1]-data['fold_beta_per_um'])]
    assert errors[0]<1e-6 and errors[1]<1e-6
    result={'reference_wavenumber_per_cm':float(independent.x[0]),
            'reference_beta_per_um':float(independent.x[1]),'matching_equation_residual':equations(independent.x).tolist(),
            'frequency_difference_per_cm':float(errors[0]),'beta_difference_per_um':float(errors[1])}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print('Independent F=dF/dbeta=0 check:',result)

if __name__=='__main__':main()
