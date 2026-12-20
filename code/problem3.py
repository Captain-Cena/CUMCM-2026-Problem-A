"""Q3 fixed-radius threshold time; inherits Q2 PDE and appendix-3 constants.

Only the *ambient boundary* is extrapolated. Local material properties remain
fully nonlinear in T and C throughout the integration. No coefficient freezing.
"""
from pathlib import Path
import json,time,hashlib,platform,os
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import diags,kron
from materials import P,ENV,properties

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/problem3';OUT.mkdir(parents=True,exist_ok=True)
VERSION='q3-v1-plateau-coupled';THRESHOLD=.15
RADII=np.linspace(0,P['R'],21)

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def save(name,x):
    (OUT/name).write_text(json.dumps(x,default=serial,ensure_ascii=False,indent=2),encoding='utf-8')

def solve(n=400,plateau=None,step_scale=1.,rtol=1e-9,max_hours=96.,
          initial=None,start_time=0.,diagnostics=True,stop_at=None,method='BDF',mesh_power=1.,event_mode='center'):
    """Adaptive BDF with center event, guarded by full-node monotonicity checks.

    step_scale multiplies maximum steps (8 s observed / 60 s early / 600 s late).
    The solver generally chooses much smaller steps when the solution changes.
    stop_at is seconds; return a reusable full-node checkpoint without root search.
    """
    started=time.perf_counter()
    if event_mode not in ('center','maximum'):raise ValueError('event_mode must be center or maximum')
    plateau=np.mean(ENV[ENV[:,0]>=10800,1:],axis=0) if plateau is None else np.asarray(plateau,float)
    R=P['R'];r=R*(1-(1-np.linspace(0,1,n+1))**mesh_power);m=n+1;dr=np.diff(r)
    faces=(r[:-1]+r[1:])/2;edges=np.r_[0,faces,R];vol=np.diff(edges**2)/2;w=vol/vol.sum()
    B0=properties(P['T0'],P['C0'])[0]
    tri=diags([np.ones(m-1),np.ones(m),np.ones(m-1)],[-1,0,1])
    sparse=kron(tri,np.ones((2,2)),format='csc')
    y=np.column_stack((np.full(m,P['T0']),np.full(m,P['C0']))).ravel() if initial is None else np.array(initial).copy()
    assert y.size==2*m
    def ambient(t):
        if t<=14400:return np.array([np.interp(t,ENV[:,0],ENV[:,1]),np.interp(t,ENV[:,0],ENV[:,2])])
        # A one-minute continuous transition avoids an artificial boundary jump.
        a=min((t-14400)/60,1.)
        return (1-a)*ENV[-1,1:]+a*plateau
    def fluxes(t,z):
        field=z.reshape(m,2);T,C=field[:,0],field[:,1];Ta,Ca=ambient(t)
        B,k,D,Bp=properties(T,C)
        ft=np.r_[0.,-faces*(k[:-1]+k[1:])/2*np.diff(T)/dr,R*P['h']*(T[-1]-Ta)]
        fc=np.r_[0.,-faces*(D[:-1]+D[1:])/2*np.diff(C)/dr,R*P['hm']*(C[-1]-Ca)]
        dT=-np.diff(ft)/(vol*B);dC=-np.diff(fc)/vol
        return T,C,B,Bp,ft,fc,dT,dC
    def rhs(t,z):
        *_,dT,dC=fluxes(t,z)
        return np.column_stack((dT,dC)).ravel()
    # Stop slightly after the true crossing so its bisection bracket stays
    # inside computed dense output, without extrapolating past a terminal event.
    def moisture_maximum(z):return float(z[1]) if event_mode=='center' else float(np.max(z[1::2]))
    def event(t,z):return moisture_maximum(z)-THRESHOLD+1e-7
    event.direction=-1;event.terminal=True
    duration=float(stop_at) if stop_at is not None else max_hours*3600
    # Preserve every observed slope change, then avoid redundant restarts.
    cuts=np.unique(np.r_[start_time,ENV[(ENV[:,0]>start_time)&(ENV[:,0]<min(14400,duration)),0],
                          [x for x in [14400.,14460.,8*3600.,duration] if start_time<x<=duration]])
    times=[start_time];data=[np.array([np.interp(RADII,r,y[0::2]),np.interp(RADII,r,y[1::2])])]
    means=[np.array([y[0::2]@w,y[1::2]@w])];step_times=[];steps=[]
    minC=float(y[1::2].min());max_outward_rise=0.;center_is_max=True;nfev=0
    min_surface_excess=float(y[-1]-ambient(start_time)[1]);monotonicity_records=[]
    balanceC=0.;balanceH=0.;cum=np.zeros(3);balance_records=[];root=None;bisect_log=[];q2check=None
    Tinit,Cinit=y[0::2],y[1::2];Hinit=float((properties(Tinit,Cinit)[0]*(Tinit-P['T0']))@w/B0);Cinitmean=float(Cinit@w)
    gx,gw=np.polynomial.legendre.leggauss(5)
    for a,b in zip(cuts[:-1],cuts[1:]):
        maxstep=(8 if a<14460 else 60 if a<8*3600 else 600)*step_scale
        sol=solve_ivp(rhs,(a,b),y,method=method,jac_sparsity=sparse,rtol=rtol,atol=rtol*.01,
                      max_step=maxstep,dense_output=True,events=None if stop_at is not None else event)
        if not sol.success:raise RuntimeError(sol.message)
        nfev+=sol.nfev;y=sol.y[:,-1].copy();end=float(sol.t[-1])
        minC=min(minC,float(sol.y[1::2].min()));center_is_max &= bool(np.all(np.max(sol.y[1::2],axis=0)-sol.y[1]<1e-10))
        max_outward_rise=max(max_outward_rise,float(np.max(np.diff(sol.y[1::2],axis=0))))
        surface_excess=sol.y[-1]-np.array([ambient(t)[1] for t in sol.t])
        excess_over_center=np.max(sol.y[1::2],axis=0)-sol.y[1]
        outward_rise=np.max(np.diff(sol.y[1::2],axis=0),axis=0)
        min_surface_excess=min(min_surface_excess,float(surface_excess.min()))
        monotonicity_records.extend(np.column_stack((sol.t,surface_excess,excess_over_center,outward_rise)))
        if event_mode=='center' and (min_surface_excess < -1e-10 or not center_is_max or max_outward_rise>1e-10):
            raise RuntimeError('Center criterion conditions failed: require net surface drying and radial monotonicity. Use event_mode=maximum for a general boundary scenario.')
        steps.extend(np.diff(sol.t));step_times.extend(sol.t[1:])
        tt=np.arange((np.floor(a/60)+1)*60,end+1e-8,60)
        if len(tt):
            yy=sol.sol(tt).T.reshape(-1,m,2)
            for t,z in zip(tt,yy):
                times.append(float(t));data.append(np.array([np.interp(RADII,r,z[:,0]),np.interp(RADII,r,z[:,1])]))
                means.append(z.T@w)
        if a<10800<=end:
            z=sol.sol(10800).reshape(m,2);q2check=np.array([np.interp(RADII,r,z[:,0]),np.interp(RADII,r,z[:,1])])
        if diagnostics:
            for lo,hi in zip(sol.t[:-1],sol.t[1:]):
                qt=(lo+hi)/2+(hi-lo)/2*gx;qy=sol.sol(qt)
                vals=[]
                for t,z in zip(qt,qy.T):
                    T,C,B,Bp,ft,fc,dT,dC=fluxes(t,z)
                    vals.append([-fc[-1]/vol.sum(),-ft[-1]/vol.sum()/B0,np.dot(w,Bp*(T-P['T0'])*dC)/B0])
                cum+=(hi-lo)/2*(gw@np.array(vals))
            T,C,B,*_=fluxes(end,y)
            bc=float(C@w-Cinitmean-cum[0]);bh=float((B*(T-P['T0']))@w/B0-Hinit-cum[1]-cum[2])
            balanceC=max(balanceC,abs(bc));balanceH=max(balanceH,abs(bh))
            balance_records.append([end,bc,bh,*cum])
        if sol.t_events is not None and len(sol.t_events[0]):
            # solve_ivp locates the first descending event. Bisect the enclosing
            # interval of the dense solution to retain an auditable time bracket.
            values=(sol.y[1] if event_mode=='center' else np.max(sol.y[1::2],axis=0))-THRESHOLD
            index=int(np.flatnonzero(values>=0)[-1])
            lo=float(sol.t[index]);hi=float(sol.t[index+1])
            true_event=lambda t:moisture_maximum(sol.sol(t))-THRESHOLD
            glo=true_event(lo);ghi=true_event(hi)
            if not(glo>=0 and ghi<0):raise RuntimeError(('Invalid threshold bracket',lo,hi,glo,ghi))
            while hi-lo>1e-4:
                mid=(lo+hi)/2;gmid=true_event(mid);bisect_log.append([lo,hi,mid,gmid])
                if gmid<0:hi=mid
                else:lo=mid
            bracket=[lo,hi];root=(lo+hi)/2
            # Strict inequality: choose the upper endpoint; physical time is
            # defined by infimum, while the rounded delivery time is conservative.
            safe_seconds=float(np.ceil(hi*10000)/10000)
            z=sol.sol(safe_seconds).reshape(m,2)
            if not(np.max(z[:,1])<THRESHOLD):raise RuntimeError('Strict stop not reached')
            times.append(safe_seconds);data.append(np.array([np.interp(RADII,r,z[:,0]),np.interp(RADII,r,z[:,1])]))
            means.append(z.T@w);y=z.ravel();break
    if stop_at is None and root is None:raise RuntimeError(f'Threshold not reached within {max_hours} h')
    T,C,B,Bp,ft,fc,dT,dC=fluxes(float(times[-1]),y)
    k=properties(T,C)[1];D=properties(T,C)[2]
    h0,h1=dr[-2:]
    weights=np.array([h1/(h0*(h0+h1)),-(h0+h1)/(h0*h1),(h0+2*h1)/(h1*(h0+h1))])
    gradT=weights@T[-3:];gradC=weights@C[-3:]
    Ta,Ca=ambient(float(times[-1]))
    meta=dict(version=VERSION,event_mode=event_mode,n=n,mesh_power=mesh_power,min_dr=float(dr.min()),max_dr=float(dr.max()),rtol=rtol,atol=rtol*.01,step_scale=step_scale,method=method,
        plateau=plateau,start_time=start_time,stop_at=stop_at,nfev=nfev,seconds=time.perf_counter()-started,
        root_seconds=root,root_hours=None if root is None else root/3600,
        bracket_seconds=None if root is None else bracket,strict_stop_seconds=None if root is None else safe_seconds,
        minC=minC,center_is_max=center_is_max,max_outward_rise=max_outward_rise,min_surface_excess=min_surface_excess,
        balanceC=balanceC,balanceH_scaled=balanceH,
        final_boundary_residual=[-k[-1]*gradT-P['h']*(T[-1]-Ta),-D[-1]*gradC-P['hm']*(C[-1]-Ca)],
        step_summary={label:{'count':int(np.sum(mask)),'median':float(np.median(np.array(steps)[mask])),'max':float(np.max(np.array(steps)[mask]))}
          for label,mask in [('observed',np.array(step_times)<=14400),('late',np.array(step_times)>14460)] if np.any(mask)})
    return dict(times=np.array(times),data=np.array(data),mean=np.array(means),radii=RADII,
                full_final=y,steps=np.column_stack((step_times,steps)),balance_records=np.array(balance_records),
                bisection=np.array(bisect_log),monotonicity_records=np.array(monotonicity_records),q2_at_3h=np.array([]) if q2check is None else q2check,meta=meta)

def cached(name,**kw):
    path=OUT/(name+'.npz');mp=OUT/(name+'.json')
    fingerprint=hashlib.sha256(ENV.tobytes()+json.dumps(P,sort_keys=True).encode()+
        Path(__file__).read_bytes()+(ROOT/'code/materials.py').read_bytes()).hexdigest()
    initial=kw.get('initial')
    initial_sha=None if initial is None else hashlib.sha256(np.asarray(initial).tobytes()).hexdigest()
    if path.exists() and mp.exists() and os.environ.get('Q3_FORCE_RECOMPUTE')!='1':
        meta=json.loads(mp.read_text(encoding='utf-8'))
        for key in ['n','mesh_power','step_scale','rtol','method','start_time','stop_at','plateau']:
            if key in kw and not np.array_equal(np.asarray(kw[key]),np.asarray(meta.get(key))):
                raise ValueError(f'Cache configuration mismatch: {name}, {key}. Set Q3_FORCE_RECOMPUTE=1.')
        if meta['version']!=VERSION:raise ValueError('Cache model version mismatch')
        if (meta.get('event_mode','maximum')==kw.get('event_mode','center')
            and meta.get('cache_fingerprint')==fingerprint
            and meta.get('initial_sha256')==initial_sha
            and meta.get('diagnostics')==kw.get('diagnostics',True)
            and meta.get('max_hours')==kw.get('max_hours',96.)):
            print('cache',name,flush=True);s=dict(np.load(path));s['meta']=meta;return s
        print('recompute outdated cache',name,flush=True)
    print('run',name,flush=True);s=solve(**kw);meta=s.pop('meta')
    meta.update(cache_fingerprint=fingerprint,initial_sha256=initial_sha,
        diagnostics=kw.get('diagnostics',True),max_hours=kw.get('max_hours',96.))
    np.savez_compressed(path,**s);save(name+'.json',meta);s['meta']=meta
    print(name,'t_hours=',meta['root_hours'],'seconds=',round(meta['seconds'],2),flush=True);return s

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');args=ap.parse_args()
    if args.pilot:
        s=cached('pilot_200',n=200,diagnostics=True)
        print(json.dumps(s['meta'],default=serial,ensure_ascii=False,indent=2))
