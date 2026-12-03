from pathlib import Path
import argparse
import csv,json,shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
parser=argparse.ArgumentParser(description='Plot the advanced Rust example outputs.')
parser.add_argument('results',type=Path)
parser.add_argument('--output-dir',type=Path,default=Path('figures'))
args=parser.parse_args();b=args.results;out=args.output_dir;out.mkdir(parents=True,exist_ok=True)
for directory,names in [('stopped-light-results',['stopped-light.csv','stopped-light.json','hyperbolic-energy-flow.csv']),('rotated-hyperbolic-results',['rotated-hyperbolic.csv','rotated-hyperbolic-fields.csv']),('qnm-cavity-results',['qnm-cavity-fields.csv','qnm-cavity.json'])]:
 for name in names:
  if (b/directory/name).exists():shutil.copyfile(b/directory/name,out/name)
for name in ['full-tensor-observables.csv','observable-curvature.csv']:
 if (b/name).exists():shutil.copyfile(b/name,out/name)
q=out/'qnm-validation';q.mkdir(exist_ok=True)
for name in ['cases.csv','convergence.csv','coordinates.csv','contributions.csv','settings.json','summary.json']:
 if (b/'qnm-advanced-evidence'/name).exists():shutil.copyfile(b/'qnm-advanced-evidence'/name,q/name)
if (out/'stopped-light.csv').exists():
    rows=list(csv.DictReader((out/'stopped-light.csv').open()));x=np.array([float(r['beta_per_um']) for r in rows]);y=np.array([float(r['wavenumber_per_cm']) for r in rows]);v=np.array([float(r['vg_over_c']) for r in rows]);fold=json.loads((out/'stopped-light.json').read_text())
    fig,ax=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    ax[0].plot(x,y,color='#006c67');ax[0].scatter([fold['fold_beta_per_um']],[fold['fold_wavenumber_per_cm']],color='#b35e31',label='Located fold',zorder=3)
    ax[0].axhline(fold['plain_reached_wavenumber_per_cm'],color='gray',linestyle=':',label='Ordinary continuation stops')
    ax[0].set(xlabel='In-plane beta (µm⁻¹)',ylabel='Spectroscopic wavenumber (cm⁻¹)',title='100 nm hBN: continuation through a fold');ax[0].legend(fontsize=8)
    ax[1].plot(x,v,color='#006c67');ax[1].axhline(0,color='gray',linestyle=':');ax[1].set(xlabel='In-plane beta (µm⁻¹)',ylabel='Group velocity / c',title='Forward and backward sides of the same branch')
    fig.savefig(out/'stopped-light.png',dpi=180)

if (out/'full-tensor-observables.csv').exists():
    d=np.genfromtxt(out/'full-tensor-observables.csv',delimiter=',',names=True)
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    ax[0].plot(d['wavelength_nm'],d['R'],label='Reflectance');ax[0].plot(d['wavelength_nm'],d['absorbed'],label='Absorptance');ax[0].set(xlabel='Wavelength (nm)',ylabel='Incident power fraction',title='Full epsilon and mu tensors');ax[0].legend()
    ax[1].plot(d['wavelength_nm'],d['dR_per_nm'],label='dR/dd');ax[1].plot(d['wavelength_nm'],d['dA_per_nm'],label='dA/dd');ax[1].set(xlabel='Wavelength (nm)',ylabel='Thickness derivative (nm⁻¹)',title='Derivatives propagated into power');ax[1].legend()
    ax[2].plot(d['wavelength_nm'],d['t01_re'],label='Re(t01)');ax[2].plot(d['wavelength_nm'],d['t01_im'],label='Im(t01)');ax[2].set(xlabel='Wavelength (nm)',ylabel='Complex amplitude component',title='Polarisation conversion');ax[2].legend()
    fig.savefig(out/'full-tensor-observables.png',dpi=180)

if (out/'observable-curvature.csv').exists():
    c=np.genfromtxt(out/'observable-curvature.csv',delimiter=',',names=True)
    fig,ax=plt.subplots(1,3,figsize=(11,3.3),constrained_layout=True)
    for a,key,label in zip(ax,['R','dR_per_nm','d2R_per_nm2'],['Reflectance','dR/dd (nm⁻¹)','d²R/dd² (nm⁻²)']):
     a.plot(c['thickness_nm'],c[key],color='#006c67');a.set(xlabel='Film thickness (nm)',ylabel=label)
    fig.savefig(out/'observable-curvature.png',dpi=180)

if (out/'qnm-cavity-fields.csv').exists() and (q/'cases.csv').exists():
    fields=np.genfromtxt(out/'qnm-cavity-fields.csv',delimiter=',',names=True)
    cases=list(csv.DictReader((q/'cases.csv').open()));case=next(x for x in cases if x['case']=='cavity_te_direct')
    convergence=[x for x in csv.DictReader((q/'convergence.csv').open()) if x['case']=='cavity_te_direct' and x['position']=='0' and x['direction']=='0']
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    e=abs(fields['Ey_re']+1j*fields['Ey_im']);ax[0].plot(fields['z_cm'],e/e.max(),color='#006c67');ax[0].axvspan(0,.3,alpha=.12,color='gray');ax[0].set(xlabel='Normal position z (cm)',ylabel='Relative |Ey|',title='Outgoing QNM: growing exterior tails')
    ax[1].loglog([float(x['relative_offset']) for x in convergence],[float(x['relative_error']) for x in convergence],'o-',color='#006c67');ax[1].set(xlabel='Relative distance to k0 pole',ylabel='Relative principal-part error',title='Independent Green function approaches residue')
    keys=['residue_error','hermitian_product_error','omitted_boundary_error'];labels=['Pole norm','Conjugated\nproduct','Omit boundary\nterms'];ax[2].bar(labels,[float(case[k]) for k in keys],color=['#006c67','#b35e31','#b35e31']);ax[2].set_yscale('log');ax[2].set(ylabel='Relative residue error',title='Normalisation and negative controls')
    fig.savefig(out/'qnm-normalisation.png',dpi=180)

print('Plotted available advanced calculation groups in', out)
