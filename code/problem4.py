"""Q4：在按相同比例均匀收缩的材料壳层上，采用干基含水率进行建模。

关于模型闭合关系、单位，以及经验热学密度与守恒的干固体密度之间的区别，请参见 `reports/PROBLEM4_MODEL.md`。

不导入 Q1–Q3 的任何内容。

"""
from pathlib import Path
import json, hashlib, platform, time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import diags, kron
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/problem4'; OUT.mkdir(parents=True,exist_ok=True)
VERSION='q4-material-shell-v1'
FORMAL_CONFIG=dict(n=1600,geometry='material',latent_basis='dry',rtol=1e-10,
                   step_scale=.25,mesh_power=1.5)
P=dict(R0=.02,L=.25,h=25.,hm=8e-7,T0=28.,C0=2.55,
       rho0=760.,rho1=90.,cp0=1850.,cp1=2150.,k0=.12,k1=.20,
       D0=4.2e-4,b=.30,E=3850.,threshold=.15)

def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x))

def save(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,default=serial,allow_nan=False),encoding='utf-8')

def inputs():
    arrays=[]; audit={}
    for name,cols in [('附件1.xlsx',3),('附件2.xlsx',2)]:
        f=ROOT/'附件'/name; wb=load_workbook(f,read_only=True,data_only=True)
        rows=list(wb.active.values); wb.close()
        a=np.asarray(rows[1:],float)
        assert a.shape[1]==cols and np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
        audit[name]=dict(headers=rows[0],shape=a.shape,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                         time_range=a[[0,-1],0],min=a.min(0),max=a.max(0))
        old=ROOT/'results'/('environment.json' if cols==3 else 'radius_input.json')
        audit[name]['matches_prior_extraction']=bool(np.array_equal(a,json.loads(old.read_text()))) if old.exists() else None
        arrays.append(a)
    arrays[1][:,1]*=.01
    save('input_audit.json',audit)
    return arrays

def properties(T,C,p=P):
    rho=p['rho0']+p['rho1']*C
    cp=p['cp0']+p['cp1']*C/(1+C)
    k=p['k0']+p['k1']*C/(1+C)
    D=p['D0']*np.exp(-p['b']/C-p['E']/(T+273.15))
    return rho*cp,k,D,p['rho1']*cp+rho*p['cp1']/(1+C)**2,rho

def latent_heat(T): return 2503000.-2386.*T

class Solver:
    def __init__(self,n=800,latent=False,geometry='material',latent_basis='dry',
                 rtol=1e-9,step_scale=1.,plateau=None,mesh_power=1.5,p=None):
        self.p=dict(P if p is None else p); self.env,self.rad=inputs()
        self.n=n; self.m=n+1; self.latent=latent; self.geometry=geometry
        assert geometry in ('material','eulerian','fixed')
        assert latent_basis in ('dry','empirical')
        self.latent_basis=latent_basis;self.rtol=rtol;self.step_scale=step_scale
        self.plateau=np.mean(self.env[self.env[:,0]>=10800,1:],axis=0) if plateau is None else np.asarray(plateau)
        self.x=1-(1-np.linspace(0,1,n+1))**mesh_power; self.dx=np.diff(self.x)
        self.edges=np.r_[0,(self.x[:-1]+self.x[1:])/2,1.]
        self.vol=np.diff(self.edges**2)/2; self.w=self.vol/self.vol.sum()
        self.sparse=kron(diags([np.ones(n),np.ones(n+1),np.ones(n)],[-1,0,1]),np.ones((2,2)),format='csc')
        self.rabs=np.arange(21)*.001; self.xout=np.linspace(0,1,101)
        self.rd0=(self.p['rho0']+self.p['rho1']*self.p['C0'])/(1+self.p['C0'])
        self.md=self.rd0*np.pi*self.p['L']*self.p['R0']**2
        self.B0=properties(self.p['T0'],self.p['C0'],self.p)[0]
        self.config=dict(version=VERSION,n=n,latent=latent,geometry=geometry,latent_basis=latent_basis,
                         rtol=rtol,atol=rtol*.01,step_scale=step_scale,plateau=self.plateau,
                         mesh_power=mesh_power,parameters=self.p)

    def ambient(self,t):
        e=self.env
        if t<=e[-1,0]: return np.array([np.interp(t,e[:,0],e[:,j]) for j in [1,2]])
        a=min(1.,(t-e[-1,0])/60)
        return (1-a)*e[-1,1:]+a*self.plateau

    def radius(self,t):
        return self.p['R0'] if self.geometry=='fixed' else float(np.interp(t,self.rad[:,0],self.rad[:,1]))

    def rate(self,t):
        if self.geometry=='fixed' or t>=self.rad[-1,0]:return 0.
        i=max(0,min(len(self.rad)-2,np.searchsorted(self.rad[:,0],t,side='right')-1))
        return (self.rad[i+1,1]-self.rad[i,1])/(self.rad[i+1,0]-self.rad[i,0])

    def advection(self,u,t):
        # Only for Eulerian-domain sensitivity, NOT material-shell baseline.
        face=np.r_[u[0],(u[:-1]+u[1:])/2,u[-1]]
        return self.rate(t)/self.radius(t)*(np.diff(self.edges**2*face)/self.vol-2*u)

    def fluxes(self,t,z):
        p=self.p;T=z[0::2];C=z[1::2];R=self.radius(t);Ta,Ca=self.ambient(t)
        B,k,D,Bp,rho=properties(T,C,p)
        _,kf,Df,_,_=properties((T[:-1]+T[1:])/2,(C[:-1]+C[1:])/2,p)
        rd=self.rd0*(p['R0']/R)**2
        mass=p['hm']*(C[-1]-Ca)
        latent=latent_heat(T[-1])*(rd if self.latent_basis=='dry' else rho[-1])*mass if self.latent else 0.
        heat=p['h']*(T[-1]-Ta)+latent
        ft=np.r_[0,-self.edges[1:-1]*kf*np.diff(T)/self.dx,R*heat]
        fc=np.r_[0,-self.edges[1:-1]*Df*np.diff(C)/self.dx,R*mass]
        dT=-np.diff(ft)/(R*R*self.vol*B);dC=-np.diff(fc)/(R*R*self.vol)
        if self.geometry=='eulerian': dT+=self.advection(T,t); dC+=self.advection(C,t)
        return T,C,B,Bp,ft,fc,dT,dC,latent,rd

    def rhs(self,t,z):
        f=self.fluxes(t,z)
        return np.column_stack((f[6],f[7])).ravel()

    def solve(self,max_hours=180.,diagnostics=True,stop_at=None):
        start=time.perf_counter();p=self.p
        y=np.column_stack((np.full(self.m,p['T0']),np.full(self.m,p['C0']))).ravel()
        duration=max_hours*3600 if stop_at is None else stop_at
        # Restarts only at real slope changes in the radius, including plateaus.
        slopes=np.diff(self.rad[:,1])/np.diff(self.rad[:,0])
        rbreak=self.rad[1:-1,0][abs(np.diff(slopes))>1e-16]
        cuts=np.unique(np.r_[0,self.env[:,0],rbreak,self.rad[-1,0],14460,28800,duration])
        cuts=cuts[(cuts>=0)&(cuts<=duration)]
        def event(t,z):return float(np.max(z[1::2])-p['threshold']+1e-7)
        event.direction=-1;event.terminal=True
        times=[];absdata=[];normdata=[];means=[];radii=[];surface=[]
        def record(t,z):
            R=self.radius(t);T=z[0::2];C=z[1::2];mask=self.rabs<=R+1e-14
            a=np.full((2,len(self.rabs)),np.nan)
            a[0,mask]=np.interp(self.rabs[mask]/R,self.x,T)
            a[1,mask]=np.interp(self.rabs[mask]/R,self.x,C)
            times.append(t);absdata.append(a);normdata.append([np.interp(self.xout,self.x,T),np.interp(self.xout,self.x,C)])
            means.append([T@self.w,C@self.w]);radii.append(R);surface.append([T[-1],C[-1]])
        record(0,y)
        nfev=0;minC=p['C0'];minT=p['T0'];maxT=p['T0'];rise=0.;excess=0.
        steps=[];bisect=[];balances=[];cum=np.zeros(4);maxmass=0.;maxheat=0.
        gx,gw=np.polynomial.legendre.leggauss(3)
        Hscale=np.pi*p['L']*p['R0']**2*self.B0
        root=None;bracket=None;safe=None
        for a,b in zip(cuts[:-1],cuts[1:]):
            ms=(8 if a<14460 else 60 if a<28800 else 600)*self.step_scale
            sol=solve_ivp(self.rhs,(a,b),y,method='BDF',jac_sparsity=self.sparse,rtol=self.rtol,
                          atol=self.rtol*.01,max_step=ms,dense_output=True,events=event if stop_at is None else None)
            if not sol.success: raise RuntimeError(sol.message)
            nfev+=sol.nfev;y=sol.y[:,-1];end=sol.t[-1]
            minC=min(minC,float(sol.y[1::2].min())); minT=min(minT,float(sol.y[0::2].min()));maxT=max(maxT,float(sol.y[0::2].max()))
            rise=max(rise,float(np.diff(sol.y[1::2],axis=0).max()));excess=max(excess,float((np.max(sol.y[1::2],axis=0)-sol.y[1]).max()))
            steps.extend(np.column_stack((sol.t[1:],np.diff(sol.t))))
            if sol.t_events is not None and len(sol.t_events[0]):
                vals=np.max(sol.y[1::2],axis=0)-p['threshold'];i=np.flatnonzero(vals>=0)[-1]
                lo,hi=sol.t[i:i+2];assert vals[i]>=0 and vals[i+1]<0
                while hi-lo>1e-4:
                    mid=(lo+hi)/2;g=float(np.max(sol.sol(mid)[1::2])-p['threshold']);bisect.append([lo,hi,mid,g])
                    if g<0:hi=mid
                    else:lo=mid
                bracket=[lo,hi];root=(lo+hi)/2;safe=float(hi);end=safe;y=sol.sol(end)
                assert np.max(y[1::2])<p['threshold']
            tt=np.arange((np.floor(a/60)+1)*60,end+1e-9,60)
            for tq,zq in zip(tt,sol.sol(tt).T):record(float(tq),zq)
            if root is not None or (stop_at is not None and b==duration):
                if not times or abs(times[-1]-end)>1e-8:record(float(end),y)
            if diagnostics:
                qt=[];qw=[]
                ends=np.r_[sol.t[sol.t<end],end]
                for lo,hi in zip(ends[:-1],ends[1:]):
                    qt.extend((lo+hi)/2+(hi-lo)/2*gx);qw.extend((hi-lo)/2*gw)
                qy=sol.sol(qt)
                for tq,wq,zq in zip(qt,qw,qy.T):
                    T,C,B,Bp,ft,fc,dT,dC,lat,rd=self.fluxes(tq,zq)
                    R=self.radius(tq);Rp=self.rate(tq)
                    # Exact semidiscrete heat identity; empirical B is retained.
                    H=2*np.pi*p['L']*R**2*np.dot(self.vol,B*(T-p['T0']))
                    heat_boundary=-2*np.pi*p['L']*ft[-1]
                    heat_other=2*Rp/R*H+2*np.pi*p['L']*R**2*np.dot(self.vol,Bp*(T-p['T0'])*dC)
                    if self.geometry=='eulerian':
                        heat_other+=2*np.pi*p['L']*R**2*np.dot(self.vol,B*self.advection(T,tq))
                        mr=-2*np.pi*p['L']*fc[-1]+2*np.pi*p['L']*R*Rp*C[-1]
                    else:mr=-2*np.pi*p['L']*rd*fc[-1]
                    cum+=wq*np.array([mr,heat_boundary,heat_other,2*np.pi*p['L']*R*lat])
                T,C,B,*_=self.fluxes(end,y);R=self.radius(end)
                mass=(np.pi*p['L']*R**2*(C@self.w)-np.pi*p['L']*p['R0']**2*p['C0']) if self.geometry=='eulerian' else self.md*(C@self.w-p['C0'])
                bm=mass-cum[0]
                H=2*np.pi*p['L']*R**2*np.dot(self.vol,B*(T-p['T0']))
                bh=(H-cum[1]-cum[2])/Hscale
                maxmass=max(maxmass,abs(bm));maxheat=max(maxheat,abs(bh))
                balances.append([end,bm,bh,*cum])
            if root is not None:break
        if root is None and stop_at is None:raise RuntimeError(f'No crossing within {max_hours} h')
        fingerprints={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),ROOT/'附件/附件1.xlsx',ROOT/'附件/附件2.xlsx']}
        meta=dict(self.config,root_hours=None if root is None else root/3600,root_seconds=root,
                  bracket_seconds=bracket,strict_stop_seconds=safe,minC=minC,minT=minT,maxT=maxT,
                  max_outward_rise=rise,center_excess=excess,center_is_max=excess<1e-10,
                  mass_residual=maxmass,mass_relative_residual=maxmass/(self.md*p['C0']) if self.geometry!='eulerian' else None,
                  heat_residual_K=maxheat,cumulative_latent_J=cum[3],dry_mass_kg=self.md,
                  final_radius_cm=100*self.radius(times[-1]),final_mean_C=means[-1][1],final_max_C=float(y[1::2].max()),
                  nfev=nfev,elapsed_seconds=time.perf_counter()-start,python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,fingerprints=fingerprints,
                  radius_extrapolated=times[-1]>self.rad[-1,0],diagnostics=diagnostics)
        return dict(times=np.array(times),radii=np.array(radii),data_abs=np.array(absdata),data_norm=np.array(normdata),
                    xout=self.xout,rabs=self.rabs,mean=np.array(means),surface=np.array(surface),full_final=y,
                    grid_x=self.x,weights=self.w,steps=np.array(steps),bisection=np.array(bisect),balances=np.array(balances),meta=meta)

def run(name,**kwargs):
    solver=Solver(**kwargs)
    if name in ('solution','latent_solution'):
        expected=dict(FORMAL_CONFIG,latent=name=='latent_solution')
        if (any(solver.config[k]!=v for k,v in expected.items()) or solver.p!=P or
            not np.array_equal(solver.plateau,solver.env[solver.env[:,0]>=10800,1:].mean(0))):
            raise ValueError('Official result names require the uniform-material formal configuration. Use a separate --name for experiments.')
    print('run',name,flush=True);s=solver.solve();meta=s.pop('meta')
    np.savez_compressed(OUT/(name+'.npz'),**s);save(name+'.json',meta);s['meta']=meta
    print(name,meta['root_hours'],'h;',round(meta['elapsed_seconds'],1),'s; balance',meta['mass_relative_residual'],meta['heat_residual_K'],flush=True)
    return s

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description='Uniform material shrinkage; defaults reproduce the provisional official configuration.')
    ap.add_argument('--n',type=int,default=1600);ap.add_argument('--latent',action='store_true')
    ap.add_argument('--name',help='Separate output name required for a nonformal experiment.')
    ap.add_argument('--rtol',type=float,default=1e-10);ap.add_argument('--step-scale',type=float,default=.25)
    a=ap.parse_args();name=a.name or ('latent_solution' if a.latent else 'solution')
    try:run(name,**dict(FORMAL_CONFIG,n=a.n,latent=a.latent,rtol=a.rtol,step_scale=a.step_scale))
    except ValueError as e:ap.error(str(e))
