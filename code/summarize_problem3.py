"""Assemble prescribed outputs and alternative stationary-boundary scenarios."""
from problem3 import *

def main():
    s=np.load(OUT/'solution.npz');meta=json.loads((OUT/'solver.json').read_text())
    times=s['times'];data=s['data'];ix=[np.flatnonzero(times==h*3600)[0] for h in range(6,55,6)]+[len(times)-1]
    save('tables.json',dict(times_hours=times[ix]/3600,moisture=data[ix,1,::5]))
    save('excel_data.json',np.column_stack((times[1:],np.round(data[1:,1],4))))
    q2=np.load(ROOT/'results/problem2_current/solution.npz')['data'][::60]
    overlap=np.max(np.abs(data[:181]-q2),axis=(0,2))
    cp=cached('mc_checkpoint_800',n=800,mesh_power=1.5,stop_at=14400,rtol=2e-8,diagnostics=False)
    scenarios=[]
    for key,label,plat in [('baseline','末1 h均值',np.mean(ENV[ENV[:,0]>=10800,1:],0)),
                           ('tail15','末1.5 h均值',np.mean(ENV[ENV[:,0]>=9000,1:],0)),
                           ('tail05','末0.5 h均值',np.mean(ENV[ENV[:,0]>=12600,1:],0)),
                           ('nominal','50℃、0.05平台',np.array([50.,.05])),
                           ('last','末条观测值',ENV[-1,1:])]:
        z=cached('scenario_'+key,n=800,mesh_power=1.5,initial=cp['full_final'],start_time=14400,
                 plateau=plat,rtol=2e-8,diagnostics=False)
        scenarios.append(dict(key=key,label=label,plateau=plat,root_hours=z['meta']['root_hours']))
    save('scenarios.json',scenarios)
    save('summary.json',dict(root_hours=meta['root_hours'],strict_stop_seconds=times[-1],
         final_C=data[-1,1,::5],final_mean_C=s['mean'][-1,1],final_center_unrounded=data[-1,1,0],
         reference_hours=56.18,difference_from_reference_h=meta['root_hours']-56.18,
         relative_difference_percent=100*(meta['root_hours']/56.18-1),
         C_center_at_reference=float(np.interp(56.18*3600,times,data[:,1,0])),
         q2_overlap_max_difference=overlap,excel_rows=len(times)-1))
    save('parameters.json',dict(version=VERSION,parameters=P,plateau=meta['plateau'],
         input_environment_sha256=hashlib.sha256((ROOT/'results/environment.json').read_bytes()).hexdigest(),
         python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
         bootstrap_seed=2026091103,quantile_error_seed=2026091104,
         source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'code').glob('*problem3.py')}))
    print(json.dumps(json.loads((OUT/'summary.json').read_text()),indent=2))

if __name__=='__main__':main()
