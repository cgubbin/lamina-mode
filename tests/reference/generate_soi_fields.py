"""Regenerate the Python reference fixture; research dependency mpmath==1.3.0.

The Maxwell root and field arithmetic lives in soi_scalar_oracle.py and does
not import Lamina. Initial beta estimates select the intended root only.
"""
import json, math
from pathlib import Path
import mpmath as mp
from soi_scalar_oracle import solve_case

estimates = {'TE': [10820379.,11543964.,12270076.], 'TM': [7563629.,8323476.,9124161.]}
rows=[]
for family in ['TE','TM']:
    for factor, beta in zip([.95,1.,1.05], estimates[family]):
        wavelength = 1.55e-6/factor
        case = {'family':family, 'factor':factor, 'k0_cm':math.tau/wavelength*.01,
                'beta_signature_cm':[beta*.01,0.], 'beta_point_cm':[beta*.01,0.]}
        solutions = [solve_case(case,dps) for dps in [50,80,120]]
        for a,b in zip(solutions,solutions[1:]):
            da=mp.mpc(*a['beta_rad_per_m']);db=mp.mpc(*b['beta_rad_per_m'])
            assert abs(da-db)<mp.mpf('1e-35')
        fields=solutions[-1]['fields']['sample_six_fields']
        rows.append({'family':family,'factor':factor,
                     'six_fields':[[[float(a),float(b)] for a,b in row] for row in fields]})
output=Path(__file__).resolve().parents[2]/'lamina-py/tests/fixtures/soi_fields.json'
output.write_text(json.dumps({'reference':'independent scalar Maxwell oracle, mpmath 1.3.0, 120 digits; exact binary inputs; upper primary=1; exp(i beta x-i omega t); H scaled by Z0','cases':rows},indent=2)+'\n')
print(output)
