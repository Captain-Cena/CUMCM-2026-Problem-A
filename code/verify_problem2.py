"""Fresh, controlled Q2 mesh comparison; does not replace delivered results.

Run: python code/verify_problem2.py
Every run recomputes experiments. All physical inputs and harmonic faces shared.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from problem2 import solve,manufactured,P,ROOT,write_json

OUT=ROOT/'results/problem2_current/validation'
OUT.mkdir(parents=True,exist_ok=True)

def run(name,**kwargs):
    print('RUN',name,flush=True)
    s=solve(**kwargs);meta=s.pop('meta')
    np.savez_compressed(OUT/(name+'.npz'),**s)
    write_json(OUT/(name+'.json'),meta)
    print('DONE',name,round(meta['seconds'],2),'seconds',flush=True)
    s['meta']=meta
    return s

def difference(a,b):
    assert np.array_equal(a['times'],b['times'])
    assert np.array_equal(a['radii'],b['radii'])
    diff=abs(a['data']-b['data'])
    where=[np.unravel_index(np.argmax(diff[:,f]),diff[:,f].shape) for f in [0,1]]
    return dict(max_absolute=diff.max(axis=(0,2)),
        where=[[a['times'][i],a['radii'][j]] for i,j in where],
        final_mean_difference=a['mean'][-1]-b['mean'][-1])

def main():
    results={};grid=[]
    for n in [400,800,1600,3200]:
        for family in ['sinh','power']:
            s=run(f'{family}_{n}',n=n,mesh_power=1.5 if family=='power' else None,
                rtol=1e-10,atol=1e-12,max_step=8,diagnostics=True)
            results[family,n]=s
            row=dict(family=family,n=n,seconds=s['meta']['seconds'],nfev=s['meta']['nfev'],
                min_dr=s['meta']['min_dr'],max_dr=s['meta']['max_dr'],
                balanceC=s['meta']['balanceC'],balanceH=s['meta']['balanceH_scaled'])
            if n>400:row['adjacent']=difference(s,results[family,n//2])
            grid.append(row);write_json(OUT/'grid.json',grid)
    # Reference agreement across grid families is separate from adjacent errors.
    cross=difference(results['power',3200],results['sinh',3200])
    write_json(OUT/'cross_family.json',cross)
    times=[];prev=None
    for step in [8,4,2]:
        s=run('production' if step==8 else f'power_step_{step}',n=1600,mesh_power=1.5,
            rtol=1e-9,atol=1e-11,max_step=step,diagnostics=True)
        row=dict(step=step,seconds=s['meta']['seconds'])
        if prev is not None:row['adjacent']=difference(s,prev)
        times.append(row);prev=s
        if step==8:production=s
    write_json(OUT/'time.json',times)
    mms=[];prev=None
    for n in [25,50,100,200]:
        s=run(f'mms_{n}',n=n,mesh_power=1.5,mms=True,duration=1200,sample=1200,
            rtol=1e-11,atol=1e-13,max_step=10,diagnostics=True)
        err=np.max(abs(s['full_final']-manufactured(s['r'],1200,P)[0]),axis=0)
        row=dict(n=n,max_error=err)
        if prev is not None:row['order']=np.log2(prev/err)
        mms.append(row);prev=err
    write_json(OUT/'mms.json',mms)
    assert mms[-1]['order'].min()>1.8
    assert production['meta']['balanceC']<1e-7
    assert production['meta']['balanceH_scaled']<1e-6
    reference=difference(production,results['power',3200])
    assert np.max(reference['max_absolute'])<5e-5
    summary=dict(status='PASS',grid=grid,cross_family=cross,time=times,mms=mms,
        production_vs_power3200=reference,final_mean=production['mean'][-1],
        production_meta=production['meta'])
    write_json(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item(),indent=2),flush=True)

if __name__=='__main__':main()
