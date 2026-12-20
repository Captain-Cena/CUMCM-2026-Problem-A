"""Current Q2: p=1.5 surface grid, harmonic faces, fully nonlinear BDF.

Explicit mesh_power=None selects sinh for optional controlled comparisons.
Outputs use results/problem2_current; historical paper/workbooks are preserved.
"""
from pathlib import Path
import hashlib,json,time,platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import diags,kron
from materials import P,ENV,properties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/problem2_current';OUT.mkdir(parents=True,exist_ok=True)
VERSION='q2-current-power1.5-harmonic'
RADII=np.linspace(0,.02,21)
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def write_json(path,x):Path(path).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=serial),encoding='utf-8')
def make_grid(n,R,stretch=3.,mesh_power=None):
    xi=np.linspace(0,1,n+1)
    if mesh_power is not None:
        if not np.isfinite(mesh_power) or mesh_power<1:raise ValueError('mesh_power must be finite and >= 1')
        r=R*(1-(1-xi)**mesh_power)
    else:
        r=R*(1-np.sinh(stretch*(1-xi))/np.sinh(stretch)) if stretch else R*xi
    faces=(r[:-1]+r[1:])/2;v=np.diff(np.r_[0,faces,R]**2)/2
    return r,faces,v,np.diff(r)
def average(a,method):
    # Faces are halfway between the two solution nodes even on the stretched
    # grid, so their normal-distance weights are 1/2 and 1/2.
    if method=='harmonic':return 2*a[:-1]*a[1:]/(a[:-1]+a[1:])
    if method=='arithmetic':return (a[:-1]+a[1:])/2
    raise ValueError('Unknown face average')
def manufactured(r,t,p):
    x=r/p['R'];e=np.exp(-t/1200);T=35+2*e*(1+x*x);C=1.2+.2*e*(1+x*x)
    Tr=4*e*x/p['R'];Cr=.4*e*x/p['R']
    Tt=-2*e*(1+x*x)/1200;Ct=-.2*e*(1+x*x)/1200
    B,k,D,_=properties(T,C,p)
    divT=k*8*e/p['R']**2+p['k_water']/(C+1)**2*Cr*Tr
    divC=D*.8*e/p['R']**2+D*(p['b']/C**2*Cr+p['E_over_R']/(T+273.15)**2*Tr)*Cr
    source=np.column_stack((B*Tt-divT,Ct-divC))
    ambient=np.array([T[-1]+k[-1]*Tr[-1]/p['h'],C[-1]+D[-1]*Cr[-1]/p['hm']])
    return np.column_stack((T,C)),source,ambient

def solve(env=ENV,n=1600,stretch=3.,face_method='harmonic',rtol=1e-9,atol=1e-11,
          max_step=8.,duration=10800.,sample=1.,p=None,diagnostics=True,mms=False,mesh_power=1.5):
    start=time.perf_counter();p=P.copy() if p is None else dict(p);env=np.asarray(env,float)
    if n<3 or stretch<0 or rtol<=0 or atol<=0 or max_step<=0 or sample<=0 or duration<=0:raise ValueError('Invalid solve settings')
    if not mms:
        if env.ndim!=2 or env.shape[1]!=3 or not np.isfinite(env).all():raise ValueError('Invalid environmental array')
        if np.any(np.diff(env[:,0])<=0) or env[0,0]>0 or env[-1,0]<duration:raise ValueError('Observations must strictly increase and cover the interval')
    r,faces,v,dr=make_grid(n,p['R'],stretch,mesh_power);m=n+1;w=v/v.sum();radii=np.linspace(0,p['R'],21)
    if mms:y=manufactured(r,0,p)[0].ravel()
    else:y=np.column_stack((np.full(m,p['T0']),np.full(m,p['C0']))).ravel()
    B0=properties(p['T0'],p['C0'],p)[0];initial=y.reshape(m,2).copy()
    H0=float(w@(properties(initial[:,0],initial[:,1],p)[0]*(initial[:,0]-p['T0']))/B0)
    C0=float(w@initial[:,1])
    def terms(t,z):
        T,C=z.reshape(m,2).T;B,k,D,Bp=properties(T,C,p)
        source=np.zeros((m,2))
        if mms:_,source,(Ta,Ca)=manufactured(r,t,p)
        else:Ta,Ca=[np.interp(t,env[:,0],env[:,j]) for j in [1,2]]
        ft=np.r_[0.,-faces*average(k,face_method)*np.diff(T)/dr,p['R']*p['h']*(T[-1]-Ta)]
        fc=np.r_[0.,-faces*average(D,face_method)*np.diff(C)/dr,p['R']*p['hm']*(C[-1]-Ca)]
        dT=-np.diff(ft)/(v*B)+source[:,0]/B;dC=-np.diff(fc)/v+source[:,1]
        return T,C,B,Bp,k,D,ft,fc,dT,dC,source
    def rhs(t,z):
        *_,dT,dC,source=terms(t,z)
        return np.column_stack((dT,dC)).ravel()
    spars=kron(diags([np.ones(m-1),np.ones(m),np.ones(m-1)],[-1,0,1]),np.ones((2,2)),format='csc')
    # Restart at actual data knots, never at arbitrary assumed 60 s intervals.
    cuts=np.array([0.,duration]) if mms else np.unique(np.r_[0.,env[(env[:,0]>0)&(env[:,0]<duration),0],duration])
    ts=np.arange(0,duration,sample,dtype=float);ts=np.r_[ts,duration]
    data=np.empty((len(ts),2,21));means=np.empty((len(ts),2))
    data[0]=np.array([np.interp(radii,r,initial[:,f]) for f in range(2)]);means[0]=initial.T@w
    gx,gw=np.polynomial.legendre.leggauss(5);cum=np.zeros(3);balances=[];steps=[]
    minC=float(initial[:,1].min());maxDcontrast=1.;max_face_D_ratio=1.;nfev=0
    def audit_values(t,z):
        T,C,B,Bp,k,D,ft,fc,dT,dC,source=terms(t,z)
        return [-fc[-1]/v.sum()+w@source[:,1],(-ft[-1]/v.sum()+w@source[:,0])/B0,w@(Bp*(T-p['T0'])*dC)/B0]
    for a,b in zip(cuts[:-1],cuts[1:]):
        sol=solve_ivp(rhs,(a,b),y,method='BDF',jac_sparsity=spars,rtol=rtol,atol=atol,max_step=max_step,dense_output=True)
        if not sol.success:raise RuntimeError(sol.message)
        nfev+=sol.nfev;y=sol.y[:,-1].copy();steps.extend(np.diff(sol.t))
        ids=np.flatnonzero((ts>a)&(ts<=b));yy=sol.sol(ts[ids]).T.reshape(-1,m,2)
        for f in range(2):data[ids,f]=np.array([np.interp(radii,r,z[:,f]) for z in yy]);means[ids,f]=yy[:,:,f]@w
        minC=min(minC,float(sol.y[1::2].min()))
        DD=properties(sol.y[0::2],sol.y[1::2],p)[2]
        maxDcontrast=max(maxDcontrast,float(np.max(DD.max(0)/DD.min(0))))
        max_face_D_ratio=max(max_face_D_ratio,float(np.max(np.maximum(DD[1:]/DD[:-1],DD[:-1]/DD[1:]))))
        if diagnostics:
            for lo,hi in zip(sol.t[:-1],sol.t[1:]):
                qt=(lo+hi)/2+(hi-lo)/2*gx;qy=sol.sol(qt)
                cum+=(hi-lo)/2*(gw@np.array([audit_values(t,z) for t,z in zip(qt,qy.T)]))
            T,C,B,*_=terms(b,y)
            balances.append([b,C@w-C0-cum[0],w@(B*(T-p['T0']))/B0-H0-cum[1]-cum[2]])
    T,C,B,Bp,k,D,*_=terms(duration,y)
    h0,h1=dr[-2:];weights=np.array([h1/(h0*(h0+h1)),-(h0+h1)/(h0*h1),(h0+2*h1)/(h1*(h0+h1))])
    Ta,Ca=manufactured(r,duration,p)[2] if mms else [np.interp(duration,env[:,0],env[:,j]) for j in [1,2]]
    boundary=[-k[-1]*(weights@T[-3:])-p['h']*(T[-1]-Ta),-D[-1]*(weights@C[-3:])-p['hm']*(C[-1]-Ca)]
    meta=dict(version=VERSION,n=n,stretch=stretch,mesh_power=mesh_power,mesh_family='power' if mesh_power is not None else 'sinh' if stretch else 'uniform',face_method=face_method,rtol=rtol,atol=atol,max_step=max_step,
        duration=duration,sample=sample,mms=mms,diagnostics=diagnostics,seconds=time.perf_counter()-start,nfev=nfev,
        minC=minC,max_spatial_D_ratio=maxDcontrast,max_adjacent_D_ratio=max_face_D_ratio,
        max_arithmetic_over_harmonic_bound=(max_face_D_ratio-1)**2/(4*max_face_D_ratio),
        min_dr=float(dr.min()),max_dr=float(dr.max()),balanceC=max([abs(x[1]) for x in balances],default=None),
        balanceH_scaled=max([abs(x[2]) for x in balances],default=None),boundary_gradient_residual=boundary,
        accepted_steps=len(steps),max_accepted_step=max(steps),parameters=p,
        environment_sha256=hashlib.sha256(env.tobytes()).hexdigest(),python=platform.python_version(),scipy=scipy.__version__)
    return dict(times=ts,radii=radii,data=data,mean=means,r=r,full_final=y.reshape(m,2),balance_records=np.array(balances),meta=meta)

def main():
    s=solve();meta=s.pop('meta');np.savez_compressed(OUT/'solution.npz',**s);write_json(OUT/'solver.json',meta)
    write_json(OUT/'tables.json',dict(times_hours=np.arange(.5,3.01,.5),temperature=s['data'][1800::1800,0,::5],moisture=s['data'][1800::1800,1,::5]))
    write_json(OUT/'excel_data.json',{name:np.column_stack((s['times'][1:],np.round(s['data'][1:,i],4))) for i,name in enumerate(['温度','水分浓度'])})
    print(json.dumps(meta,ensure_ascii=False,indent=2,default=serial))

if __name__=='__main__':main()
