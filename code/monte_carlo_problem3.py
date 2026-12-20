"""Paired block-bootstrap propagation through the full nonlinear Q3 PDE.

No response surrogate and no frozen material coefficients. Each replicate
changes only the future stationary ambient mean; the first four hours are fixed.
"""
import concurrent.futures
from problem3 import *

_INITIAL=None
def init_worker(state):
    global _INITIAL;_INITIAL=state
def worker(item):
    i,plateau=item
    s=solve(n=800,mesh_power=1.5,initial=_INITIAL,start_time=14400,
            plateau=plateau,diagnostics=False,rtol=2e-8,step_scale=1.)
    return i,s['meta']['root_hours'],s['meta']['nfev'],s['meta']['seconds']

def main():
    cp=cached('mc_checkpoint_800',n=800,mesh_power=1.5,stop_at=14400,rtol=2e-8,diagnostics=False)
    draws=np.load(OUT/'bootstrap_plateaus.npz')['plateaus'];records=[]
    path=OUT/'monte_carlo_raw.json'
    provenance=OUT/'monte_carlo_cache.json'
    fingerprint=hashlib.sha256(draws.tobytes()+cp['full_final'].tobytes()+ENV.tobytes()+
        json.dumps(P,sort_keys=True).encode()+Path(__file__).read_bytes()+
        (ROOT/'code/problem3.py').read_bytes()+(ROOT/'code/materials.py').read_bytes()).hexdigest()
    if path.exists() and provenance.exists() and os.environ.get('Q3_FORCE_RECOMPUTE')!='1':
        if json.loads(provenance.read_text(encoding='utf-8')).get('fingerprint')==fingerprint:
            records=json.loads(path.read_text(encoding='utf-8'))
    # Clear stale records before publishing the matching resume signature.
    save('monte_carlo_raw.json',records)
    save('monte_carlo_cache.json',dict(fingerprint=fingerprint,samples=len(draws)))
    done={x[0] for x in records};items=[(i,p) for i,p in enumerate(draws) if i not in done]
    started=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,initializer=init_worker,initargs=(cp['full_final'],)) as pool:
        for result in pool.map(worker,items,chunksize=4):
            records.append(result)
            if len(records)%32==0:
                save('monte_carlo_raw.json',records);print('MC',len(records),'/',len(draws),'elapsed',round(time.perf_counter()-started,1),flush=True)
    records=sorted(records);save('monte_carlo_raw.json',records)
    times=np.array([x[1] for x in records]);rng=np.random.default_rng(2026091104)
    resamples=times[rng.integers(0,len(times),size=(2000,len(times)))]
    endpts=np.quantile(resamples,[.025,.975],axis=1)
    conv=[dict(samples=n,quantiles=np.quantile(times[:n],[.025,.5,.975])) for n in [128,256,512]]
    # A small numerical cross-check uses the exact same 4h observations and two
    # finer PDE resolutions, separate from random sampling variation.
    baseline=cached('mc_baseline_800',n=800,mesh_power=1.5,initial=cp['full_final'],start_time=14400,
                    rtol=2e-8,diagnostics=False)
    cp2=cached('mc_checkpoint_1600',n=1600,mesh_power=1.5,stop_at=14400,rtol=2e-8,diagnostics=False)
    checks=[]
    for i in list(np.argsort(times)[:3])+list(np.argsort(times)[-3:]):
        z=solve(n=1600,mesh_power=1.5,initial=cp2['full_final'],start_time=14400,
                plateau=draws[i],diagnostics=False,rtol=2e-8)
        checks.append(dict(replicate=int(i),n800_hours=times[i],n1600_hours=z['meta']['root_hours'],
                           difference_h=z['meta']['root_hours']-times[i]))
    save('monte_carlo_summary.json',dict(samples=len(times),seed=2026091103,block_minutes=5,
        quantiles=np.quantile(times,[.025,.5,.975]),mean=times.mean(),sd=times.std(ddof=1),
        lower_quantile_MC_se=np.std(endpts[0],ddof=1),upper_quantile_MC_se=np.std(endpts[1],ddof=1),
        convergence=conv,numerical_checks=checks,baseline_mc_hours=baseline['meta']['root_hours'],
        scope='95% percentile interval for threshold-time uncertainty induced by estimating a stationary future ambient mean from the final observed hour. Conditional on the PDE, fixed material parameters, selected tail window and stationary extension; not a general physical prediction interval.',
        wall_seconds_this_run=time.perf_counter()-started))
    print('MC COMPLETE',np.quantile(times,[.025,.5,.975]),flush=True)
if __name__=='__main__':main()
