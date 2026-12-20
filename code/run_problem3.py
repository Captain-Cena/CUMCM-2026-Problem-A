"""Fresh formal Q3 solve; no named cache is reused."""
from problem3 import solve,OUT,save,np

def main():
    s=solve(n=3200,mesh_power=1.5,step_scale=.25,rtol=1e-10,event_mode='center')
    meta=s.pop('meta')
    np.savez_compressed(OUT/'solution.npz',**s)
    save('solver.json',meta)
    print('Q3 formal root / h:',meta['root_hours'],flush=True)

if __name__=='__main__':main()
