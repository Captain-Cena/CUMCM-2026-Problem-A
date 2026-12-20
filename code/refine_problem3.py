"""Surface-graded FV refinement after observed uniform-mesh boundary error."""
from problem3 import *
def main():
    rows=[];prev=None
    for n in [400,800,1600,3200]:
        s=cached('graded_'+str(n),n=n,mesh_power=1.5,step_scale=1.,rtol=1e-9)
        row={k:s['meta'][k] for k in ['n','mesh_power','min_dr','root_hours','seconds','balanceC','balanceH_scaled','final_boundary_residual']}
        if prev is not None:
            common=min(len(s['times']),len(prev['times']))-1
            row['max_common_C_difference']=float(np.max(abs(s['data'][:common,1]-prev['data'][:common,1])))
            row['time_difference_h']=s['meta']['root_hours']-prev['meta']['root_hours']
            row['relative_time_difference']=abs(row['time_difference_h'])/s['meta']['root_hours']
        rows.append(row);save('graded_convergence.json',rows);prev=s
    prev=None;temporal=[]
    for scale in [1.,.5,.25]:
        s=cached('time_'+str(scale),n=3200,mesh_power=1.5,step_scale=scale,rtol=1e-10)
        row=dict(step_scale=scale,root_hours=s['meta']['root_hours'])
        if prev is not None:
            common=min(len(s['times']),len(prev['times']))-1
            row['max_common_C_difference']=float(np.max(abs(s['data'][:common,1]-prev['data'][:common,1])))
            row['time_difference_h']=s['meta']['root_hours']-prev['meta']['root_hours']
        temporal.append(row);save('temporal_convergence.json',temporal);prev=s
    meta=s.pop('meta');np.savez_compressed(OUT/'solution.npz',**s);save('solver.json',meta)
    print('Q3 main solution saved',meta['root_hours'],flush=True)
if __name__=='__main__':main()
