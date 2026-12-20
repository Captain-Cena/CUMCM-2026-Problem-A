"""采用与 Q3 一致的配对分块 Bootstrap 方法，分别对两个完整的非线性 Q4 偏微分方程模型进行计算。

两个模型共用的 0–4 h 实测轨迹分别独立设置检查点并保存。

对于每一个 Bootstrap 重复样本，均从 4 h 之后继续对完整状态进行积分求解，不使用任何响应面或代理模型进行近似。

"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,time,hashlib,argparse,concurrent.futures
import numpy as np
from scipy.integrate import solve_ivp
import problem4 as model
from problem4 import ROOT,Solver,serial

OUT=ROOT/'results/problem4_monte_carlo';OUT.mkdir(exist_ok=True)
WORK={};CHECKPOINT={}
RTOL=2e-8

def save(name,data):
    dest=OUT/name;tmp=dest.with_suffix(dest.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=serial,allow_nan=False),encoding='utf-8')
    tmp.replace(dest)

def regenerate_draws(env):
    tail=env[env[:,0]>=10800,1:]
    rng=np.random.default_rng(2026091103)
    for block in [1,5,10,15]:
        starts=rng.integers(0,len(tail),size=(4096,int(np.ceil(len(tail)/block))))
        index=(starts[:,:,None]+np.arange(block)[None,None,:])%len(tail)
        sample=tail[index.reshape(4096,-1)[:,:len(tail)]].mean(1)
        if block==5:draws=sample[:512].copy()
    old=np.load(ROOT/'results/problem3/bootstrap_plateaus.npz')['plateaus']
    assert np.array_equal(draws,old),'Q3 draws differ from regeneration using original attachment'
    np.savez_compressed(OUT/'bootstrap_plateaus.npz',plateaus=draws,tail=tail)
    save('sampling_protocol.json',dict(seed=2026091103,endpoint_resampling_seed=2026091104,
        samples=512,block_minutes=5,tail_points=len(tail),tail_hours=[3,4],transition_seconds=60,
        paired_temperature_humidity=True,identical_to_q3=True,plateau=tail.mean(0),
        sampled_plateau_quantiles=np.quantile(draws,[.025,.5,.975],axis=0),
        observed_0_4h_fixed=True,parameters_and_radius_curve_fixed=True,
        scope='Conditional uncertainty in a stationary future ambient mean; not future trajectories, model uncertainty or a general prediction interval.'))
    return draws

def checkpoint(n,latent):
    tag=f'checkpoint_{int(latent)}_{n}'
    # Reuse only when solver and both original inputs match, independent of MC driver edits.
    fp=hashlib.sha256((ROOT/'code/problem4.py').read_bytes()+
        (ROOT/'附件/附件1.xlsx').read_bytes()+(ROOT/'附件/附件2.xlsx').read_bytes()+
        repr((n,latent,RTOL)).encode()).hexdigest()
    mp=OUT/(tag+'.json');zp=OUT/(tag+'.npz')
    if mp.exists() and zp.exists():
        meta=json.loads(mp.read_text(encoding='utf-8'))
        if meta.get('checkpoint_fingerprint')==fp:
            return np.load(zp)['full_final'].copy(),meta
    s=Solver(n=n,latent=latent,rtol=RTOL).solve(stop_at=14400,diagnostics=False)
    meta=s.pop('meta');meta['checkpoint_fingerprint']=fp
    np.savez_compressed(zp,full_final=s['full_final'],grid_x=s['grid_x'])
    save(tag+'.json',meta)
    print('checkpoint',n,latent,round(meta['elapsed_seconds'],2),'s',flush=True)
    return s['full_final'],meta

def tail_solve(s,initial,plateau,step_scale=1.):
    """Same RHS, cuts, adaptive BDF and full-field bisection as the formal solver.
    Omits minute-by-minute output interpolation and quadrature diagnostics.
    """
    started=time.perf_counter();s.plateau=np.asarray(plateau,float)
    y=initial.copy();duration=180*3600.;nfev=0;accepted=0
    slopes=np.diff(s.rad[:,1])/np.diff(s.rad[:,0])
    rbreak=s.rad[1:-1,0][abs(np.diff(slopes))>1e-16]
    cuts=np.unique(np.r_[14400,s.env[:,0],rbreak,s.rad[-1,0],14460,28800,duration])
    cuts=cuts[(cuts>=14400)&(cuts<=duration)]
    minC=float(y[1::2].min());minT=float(y[0::2].min());maxT=float(y[0::2].max())
    maxrise=0.;maxexcess=0.;bracket=None;history=[]
    def event(t,z):return float(np.max(z[1::2])-s.p['threshold']+1e-7)
    event.terminal=True;event.direction=-1
    for a,b in zip(cuts[:-1],cuts[1:]):
        ms=(8 if a<14460 else 60 if a<28800 else 600)*step_scale
        sol=solve_ivp(s.rhs,(a,b),y,method='BDF',jac_sparsity=s.sparse,rtol=s.rtol,
            atol=s.rtol*.01,max_step=ms,dense_output=True,events=event)
        if not sol.success:raise RuntimeError(sol.message)
        nfev+=sol.nfev;accepted+=len(sol.t)-1;y=sol.y[:,-1]
        C=sol.y[1::2];T=sol.y[0::2]
        minC=min(minC,float(C.min()));minT=min(minT,float(T.min()));maxT=max(maxT,float(T.max()))
        maxrise=max(maxrise,float(np.diff(C,axis=0).max()))
        maxexcess=max(maxexcess,float((C.max(0)-C[0]).max()))
        if len(sol.t_events[0]):
            vals=C.max(0)-s.p['threshold'];i=np.flatnonzero(vals>=0)[-1]
            lo,hi=sol.t[i:i+2]
            assert vals[i]>=0 and vals[i+1]<0
            while hi-lo>1e-4:
                mid=(lo+hi)/2;g=float(sol.sol(mid)[1::2].max()-s.p['threshold'])
                history.append([float(lo),float(hi),float(mid),g])
                if g<0:hi=mid
                else:lo=mid
            bracket=[float(lo),float(hi)];y=sol.sol(hi)
            assert float(y[1::2].max())<s.p['threshold']
            break
    if bracket is None:raise RuntimeError('No threshold crossing within 180 h')
    t=sum(bracket)/2;f=s.fluxes(bracket[1],y);R=s.radius(t);A=2*np.pi*s.p['L']*R
    mdot=s.md*np.dot(s.w,f[7]);expected=-A*f[-1]*s.p['hm']*(y[-1]-s.ambient(t)[1])
    err=float(abs(mdot-expected)/max(abs(expected),1e-20))
    assert minC>0 and np.isfinite(y).all() and err<1e-9
    return dict(root_hours=t/3600,bracket_seconds=bracket,strict_stop_seconds=bracket[1],
        final_max_C=float(y[1::2].max()),final_radius_cm=100*R,minC=minC,minT_after4h=minT,
        maxT_after4h=maxT,max_outward_rise=maxrise,center_excess=maxexcess,
        final_water_flux_identity_relative_error=err,nfev=nfev,accepted_steps=accepted,
        seconds=time.perf_counter()-started,bisection=history)

def initialize(env,rad,states):
    global WORK,CHECKPOINT
    # Workers reuse validated read-only inputs and do not race writing input_audit.json.
    model.inputs=lambda:(env.copy(),rad.copy())
    WORK={latent:Solver(n=800,latent=latent,rtol=RTOL) for latent in [False,True]}
    CHECKPOINT=states

def worker(item):
    i,p=item;results={}
    for latent,label in [(False,'main'),(True,'latent')]:
        results[label]=tail_solve(WORK[latent],CHECKPOINT[latent],p)
    return dict(replicate=int(i),plateau=list(p),**results)

def setup():
    env,rad=model.inputs();draws=regenerate_draws(env)
    states={};metas={}
    for latent in [False,True]:states[latent],metas[str(latent)]=checkpoint(800,latent)
    fp=hashlib.sha256(Path(__file__).read_bytes()+(ROOT/'code/problem4.py').read_bytes()+
        env.tobytes()+rad.tobytes()+draws.tobytes()+b''.join(states[k].tobytes() for k in [False,True])).hexdigest()
    return env,rad,draws,states,metas,fp

def run(limit,workers):
    env,rad,draws,states,metas,fp=setup();records=[]
    p=OUT/'monte_carlo_raw.json';cache=OUT/'cache.json'
    if p.exists() and cache.exists() and json.loads(cache.read_text()).get('fingerprint')==fp:
        records=json.loads(p.read_text())
    save('monte_carlo_raw.json',records)
    save('cache.json',dict(fingerprint=fp,n=800,rtol=RTOL,checkpoints=metas,
        method='FVM+BDF+full-field bisection',samples=512,models=['main','latent'],
        model_source_sha256=hashlib.sha256((ROOT/'code/problem4.py').read_bytes()).hexdigest()))
    done={r['replicate'] for r in records};items=[(i,p) for i,p in enumerate(draws[:limit]) if i not in done]
    started=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers,initializer=initialize,initargs=(env,rad,states)) as pool:
        futures=[pool.submit(worker,item) for item in items]
        for f in concurrent.futures.as_completed(futures):
            records.append(f.result())
            if len(records)%16==0 or len(records)==limit:
                save('monte_carlo_raw.json',sorted(records,key=lambda r:r['replicate']))
                print('MC pairs',len(records),'/',limit,'elapsed',round(time.perf_counter()-started,1),'s',flush=True)
    records=sorted(records,key=lambda r:r['replicate']);save('monte_carlo_raw.json',records)
    print('Completed',len(records),'pairs; wall',round(time.perf_counter()-started,1),'s',flush=True)

def checks():
    env,rad,draws,states,metas,fp=setup()
    assert json.loads((OUT/'cache.json').read_text())['fingerprint']==fp
    raw=json.loads((OUT/'monte_carlo_raw.json').read_text());assert len(raw)==512
    output=[];baseline=[]
    for latent,label in [(False,'main'),(True,'latent')]:
        s=Solver(n=800,latent=latent,rtol=RTOL)
        center=env[env[:,0]>=10800,1:].mean(0)
        z=tail_solve(s,states[latent],center)
        full=s.solve(diagnostics=True)
        err=abs(full['meta']['root_hours']-z['root_hours'])*3600
        assert err<.05,err
        baseline.append(dict(model=label,mc_baseline=z,full_from0=full['meta'],restart_difference_s=err,
            tighter_steps=[tail_solve(s,states[latent],center,step_scale=q) for q in [.5,.25]]))
        times=np.array([r[label]['root_hours'] for r in raw])
        state2,meta2=checkpoint(1600,latent);s2=Solver(n=1600,latent=latent,rtol=RTOL)
        for i in list(np.argsort(times)[:3])+list(np.argsort(times)[-3:]):
            fine=tail_solve(s2,state2,draws[i])
            output.append(dict(model=label,replicate=int(i),n800_hours=times[i],n1600=fine,
                difference_seconds=(fine['root_hours']-times[i])*3600))
            print('fine check',label,int(i),output[-1]['difference_seconds'],'s',flush=True)
    save('numerical_checks.json',dict(baselines=baseline,extremes=output,
        scope='From-zero vs checkpoint, two smaller step caps, six extreme draws per model at N=1600. Full-model baseline quadrature balances retained.'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['run','checks'],default='run')
    ap.add_argument('--limit',type=int,default=512);ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args()
    if a.stage=='run':run(a.limit,a.workers)
    else:checks()
if __name__=='__main__':main()
