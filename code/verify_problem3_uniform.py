"""Optional Q3 uniform-grid convergence reference; not the production entry."""
from problem3 import *
def main():
    rows=[];prev=None
    for n in [400,800,1600,3200,6400]:
        s=cached('space_'+str(n),n=n,mesh_power=1.,step_scale=1.,rtol=1e-9)
        row={k:s['meta'][k] for k in ['n','root_hours','seconds','balanceC','balanceH_scaled','final_boundary_residual']}
        if prev is not None:
            common=min(len(s['times']),len(prev['times']))-1
            row['max_common_C_difference']=float(np.max(abs(s['data'][:common,1]-prev['data'][:common,1])))
            row['time_difference_h']=s['meta']['root_hours']-prev['meta']['root_hours']
        rows.append(row);save('spatial_convergence.json',rows);prev=s
    print('spatial refinement complete',flush=True)
if __name__=='__main__':main()
