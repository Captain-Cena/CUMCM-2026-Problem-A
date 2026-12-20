"""Match the Q2 paper sensitivity experiment to the p=1.5 mesh."""
import json
import numpy as np
from problem2 import ROOT,P,solve,write_json
O=ROOT/'results/problem2_current'

def run(name,p):
    s=solve(n=400,mesh_power=1.5,rtol=1e-9,atol=1e-11,max_step=8,sample=60,p=p,diagnostics=False)
    meta=s.pop('meta');np.savez_compressed(O/(name+'.npz'),**s);write_json(O/(name+'.json'),meta)
    print(name,'done',flush=True)
    return s

base=run('sensitivity_base',P)['mean'][-1,1];rows=[]
for param in ['h','hm','D0','b','E_over_R']:
    values=[]
    for factor in [.99,1.01]:
        p=dict(P);p[param]*=factor
        values.append(float(run(f'sensitivity_{param}_{factor}',p)['mean'][-1,1]))
    rows.append(dict(parameter=param,mean_C=values,relative_change_percent=100*(np.array(values)/base-1),
        normalized_central_sensitivity=(values[1]-values[0])/(.02*base)))
write_json(O/'sensitivity.json',dict(baseline_mean_C=base,perturbation_percent=1,mesh_power=1.5,n=400,
    rtol=1e-9,atol=1e-11,max_step=8,rows=rows))
env=np.array([[0.,P['T0'],P['C0']],[60.,P['T0'],P['C0']]])
s=solve(env=env,n=80,mesh_power=1.5,duration=60,sample=1)
err=np.max(abs(s['data']-np.array([P['T0'],P['C0']])[None,:,None]),axis=(0,2))
assert np.max(err)==0
write_json(O/'equilibrium.json',dict(max_error=err,meta=s['meta']))
print('Power sensitivity and equilibrium complete',flush=True)
