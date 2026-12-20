"""Analytical temperature + conservative nonlinear moisture, revision q1-v2.
All submitted temperatures use Bessel/Duhamel series. The original heat FV
solver is retained only as an independent validation reference.
No measured herb fields are available: outputs are conditional model solutions.
"""
from pathlib import Path
import json, time, platform
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import diags, block_diag, lil_matrix
from scipy.special import j0, j1
from scipy.optimize import brentq
from analytical import radial_series, lumped_exact

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
P=dict(R=.02,L=.25,rho=820.,cp=2600.,k=.36,h=25.,hm=8e-7,D0=7e-9,b=.89,T0=28.,C0=2.55)
ENV=np.array(json.loads((OUT/'environment.json').read_text(encoding='utf-8')))
TIMES=np.arange(1801.)
RADII=np.linspace(0,.02,21)

def run(n=400,step=2.,rtol=1e-9,p=None,mode='actual',duration=1800):
    p=P.copy() if p is None else p
    R=p['R']; r=np.linspace(0,R,n+1); dr=R/n; m=n+1
    faces=(r[:-1]+r[1:])/2
    edges=np.r_[0,faces,R]; vol=np.diff(edges**2)/2; w=vol/vol.sum()
    alpha=p['k']/(p['rho']*p['cp']); ht=p['h']/(p['rho']*p['cp'])
    def ambient(t):
        if mode!='actual': return p['T0'],p['C0']
        return np.interp(t,ENV[:,0],ENV[:,1]), np.interp(t,ENV[:,0],ENV[:,2])
    def rhs(t,y):
        T=y[:m]; C=y[m:2*m]; Ta,Ca=ambient(t)
        D=p['D0']*np.exp(-p['b']/C)
        ft=np.r_[0.,-faces*alpha*np.diff(T)/dr,R*ht*(T[-1]-Ta)]
        fc=np.r_[0.,-faces*(D[:-1]+D[1:])/2*np.diff(C)/dr,R*p['hm']*(C[-1]-Ca)]
        return np.r_[-np.diff(ft)/vol,-np.diff(fc)/vol,-ft[-1]/vol.sum(),-fc[-1]/vol.sum()]
    tri=diags([np.ones(m-1),np.ones(m),np.ones(m-1)],[-1,0,1])
    spars=lil_matrix((2*m+2,2*m+2)); spars[:2*m,:2*m]=block_diag((tri,tri)); spars[-2,m-1]=1; spars[-1,2*m-1]=1
    spars=spars.tocsr()
    y=np.r_[np.full(m,p['T0']),np.full(m,p['C0']),0.,0.]
    eigen=None
    if mode=='eigen':
        Bi=p['h']*R/p['k']; mu=brentq(lambda z:z*j1(z)-Bi*j0(z),1e-8,2.4048)
        y[:m]+=j0(mu*r/R); eigen=(mu,alpha)
    initmean=np.array([y[:m]@w,y[m:2*m]@w])
    sample_times=np.arange(duration+1.)
    data=np.zeros((len(sample_times),2,21)); means=np.zeros((len(sample_times),2)); cumul=np.zeros_like(means)
    data[0]=[np.interp(RADII,r,y[:m]),np.interp(RADII,r,y[m:2*m])]; means[0]=initmean
    nfev=0; peakbalance=0.; minC=np.inf; boundary_error=[0.,0.]
    for a in range(0,duration,60):
        b=min(a+60,duration); ts=np.arange(a+1,b+1.)
        sol=solve_ivp(rhs,(a,b),y,method='BDF',t_eval=ts,rtol=rtol,atol=rtol*.01,max_step=step,jac_sparsity=spars)
        if not sol.success: raise RuntimeError(sol.message)
        nfev+=sol.nfev; yy=sol.y.T; y=yy[-1].copy(); ix=ts.astype(int)
        data[ix,0,:]=np.array([np.interp(RADII,r,v[:m]) for v in yy])
        data[ix,1,:]=np.array([np.interp(RADII,r,v[m:2*m]) for v in yy])
        means[ix]=np.stack([yy[:,:m]@w,yy[:,m:2*m]@w],axis=1); cumul[ix]=yy[:,-2:]
        peakbalance=max(peakbalance,float(np.max(np.abs(means[ix]-initmean-cumul[ix]))))
        minC=min(minC,float(yy[:,m:2*m].min()))
    if mode=='eigen':
        mu,alpha=eigen; exact=p['T0']+np.exp(-alpha*mu**2*duration/R**2)*j0(mu*RADII/R)
        eigen_error=float(np.max(np.abs(data[-1,0]-exact)))
    else: eigen_error=None
    Ta,Ca=ambient(duration)
    gradT=(3*y[m-1]-4*y[m-2]+y[m-3])/(2*dr)
    gradC=(3*y[2*m-1]-4*y[2*m-2]+y[2*m-3])/(2*dr)
    residualT=-p['k']*gradT-p['h']*(y[m-1]-Ta)
    residualC=-p['D0']*np.exp(-p['b']/y[2*m-1])*gradC-p['hm']*(y[2*m-1]-Ca)
    return dict(data=data,mean=means,cumulative=cumul,n=n,step=step,rtol=rtol,nfev=nfev,balance=peakbalance,minC=minC,eigen_error=eigen_error,boundary_gradient_residual=[residualT,residualC])

def serial(obj):
    if isinstance(obj,np.ndarray): return obj.tolist()
    if isinstance(obj,np.generic): return obj.item()
    raise TypeError(type(obj))
def save(name,obj): (OUT/name).write_text(json.dumps(obj,default=serial,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    start=time.perf_counter(); convergence=[]; previous=None
    for n in [100,200,400,800,1600,3200,6400]:
        s=run(n,2); delta=None if previous is None else np.max(np.abs(s['data']-previous['data']),axis=(0,2))
        convergence.append(dict(n=n,step=2,max_delta=delta,final=s['data'][-1,:,::5],mean=s['mean'][-1],balance=s['balance'],nfev=s['nfev']))
        print('grid',n,'max_delta',delta,flush=True)
        previous=s
        if n>=400 and np.max(delta)<2e-5: break
    fine=s
    timeconv=[]
    for step in [4.,2.,1.]:
        s=run(fine['n'],step,1e-10)
        timeconv.append(dict(step=step,data=s['data']))
        print('time refinement',step,flush=True)
    temporal=[]
    for i,z in enumerate(timeconv): temporal.append(dict(step=z['step'],max_delta=None if i==0 else np.max(np.abs(z['data']-timeconv[i-1]['data']),axis=(0,2))))
    official=s
    reference_T=s['data'][:,0].copy(); reference_mean_T=s['mean'][:,0].copy()
    alpha=P['k']/(P['rho']*P['cp']); beta=P['h']/(P['rho']*P['cp'])
    Dstar=P['D0']*np.exp(-P['b']/P['C0'])
    series_conv=[]; prevT=prevC=None
    for modes in [50,100,200,400,800]:
        heat=radial_series(alpha,beta,P['R'],P['T0'],ENV[:,0],ENV[:,1],TIMES,RADII,modes)
        frozen=radial_series(Dstar,P['hm'],P['R'],P['C0'],ENV[:,0],ENV[:,2],TIMES,RADII,modes)
        series_conv.append(dict(modes=modes,T_delta=None if prevT is None else float(np.max(abs(heat['field']-prevT))),C_constant_delta=None if prevC is None else float(np.max(abs(frozen['field']-prevC)))))
        prevT=heat['field'];prevC=frozen['field']
        print('series',modes,series_conv[-1],flush=True)
    official['data'][:,0]=heat['field'];official['mean'][:,0]=heat['mean'];official['cumulative'][:,0]=heat['cumulative']
    lump=np.column_stack([lumped_exact(2*beta/P['R'],P['T0'],ENV[:,0],ENV[:,1],TIMES),lumped_exact(2*P['hm']/P['R'],P['C0'],ENV[:,0],ENV[:,2],TIMES)])
    eq=radial_series(alpha,beta,P['R'],28.,[0,1800],[28.,28.],TIMES,RADII,100)
    analytic_check=dict(mode_convergence=series_conv,max_T_vs_FV=float(np.max(abs(heat['field']-reference_T))),max_mean_T_vs_FV=float(np.max(abs(heat['mean']-reference_mean_T))),heat_balance=heat['balance'],heat_boundary_flux_residual_W_m2=heat['boundary_residual']*P['rho']*P['cp'],constant_C_balance=frozen['balance'],constant_C_initial_projection_error=frozen['initial_projection_error'],constant_C_final=frozen['field'][-1,::5],constant_C_mean_final=frozen['mean'][-1],constant_C_max_vs_nonlinear=float(np.max(abs(frozen['field']-official['data'][:,1]))),equilibrium_error=float(np.max(abs(eq['field']-28.))))
    assert series_conv[-1]['T_delta']<1e-7
    assert series_conv[-1]['C_constant_delta']<1e-7
    assert analytic_check['max_T_vs_FV']<1e-6
    assert heat['balance']<1e-7 and heat['boundary_residual']<1e-12
    save('analytical_checks.json',analytic_check)
    np.savez_compressed(OUT/'analytical.npz',T=heat['field'],C_constant=frozen['field'],T_mean=heat['mean'],C_constant_mean=frozen['mean'],T_FV=reference_T,T_mean_FV=reference_mean_T,mu_T=heat['mu'],A_T=heat['A'],lambda_T=heat['lambdas'],mu_C=frozen['mu'],A_C=frozen['A'])
    tests=[]
    for n in [50,100,200]:
        z=run(n,2,mode='eigen',duration=600); tests.append(dict(n=n,error=z['eigen_error']))
    z=run(100,4,mode='equilibrium',duration=120)
    tests.append(dict(equilibrium_error=float(np.max(np.abs(z['data']-np.array([28,2.55])[None,:,None])))))
    sensitivity=[]
    for key in ['h','hm','D0']:
        for fac in [.9,1.1]:
            p=P.copy(); p[key]*=fac; z=run(400,2,p=p)
            hs=radial_series(p['k']/(p['rho']*p['cp']),p['h']/(p['rho']*p['cp']),p['R'],p['T0'],ENV[:,0],ENV[:,1],TIMES,RADII,800)
            z['mean'][-1,0]=hs['mean'][-1];z['data'][-1,0]=hs['field'][-1]
            sensitivity.append(dict(parameter=key,factor=fac,mean=z['mean'][-1],final=z['data'][-1,:,::5]))
    np.savez_compressed(OUT/'solution.npz',time=TIMES,radius=RADII,T=official['data'][:,0],C=official['data'][:,1],mean=official['mean'],cumulative=official['cumulative'],lumped=lump)
    save('convergence.json',dict(spatial=convergence,temporal=temporal,verification=tests))
    save('sensitivity.json',sensitivity)
    save('parameters.json',dict(version='q1-v2-analytical',parameters=P,environment='piecewise linear, 60 s knots',solver='T: Bessel/Duhamel, 800 modes, exact segment integration; nonlinear C: scipy BDF; lumped: exact exponential segments',temperature_modes=800,constant_C_modes=800,n=official['n'],max_step=official['step'],rtol=official['rtol'],atol=official['rtol']*.01,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,seed='not applicable: deterministic',events='C: restart at each 60 s knot; T: exact segment transfer; no state jumps',elapsed_s=time.perf_counter()-start))
    idx=[100,300,600,900,1200,1500,1800]
    save('paper_tables.json',dict(time=idx,radius_cm=[0,.5,1,1.5,2],T=official['data'][idx,0,::5],C=official['data'][idx,1,::5]))
    save('excel_data.json',{name:[[int(t),*np.round(row,4).tolist()] for t,row in zip(TIMES[1:],official['data'][1:,i,:])] for i,name in enumerate(['温度','水分浓度'])})
    for i,name in enumerate(['temperature','moisture']): np.savetxt(OUT/f'{name}.csv',np.c_[TIMES,official['data'][:,i,:]],delimiter=',',header='time_s,'+','.join(f'r_{r*100:.1f}_cm' for r in RADII),comments='',fmt='%.10f')
    summary=dict(final_T=official['data'][-1,0,::5],final_C=official['data'][-1,1,::5],final_mean=official['mean'][-1],lumped_final=lump[-1],balance=official['balance'],minC=official['minC'],boundary_gradient_residual=official['boundary_gradient_residual'],alpha=P['k']/(P['rho']*P['cp']),D_initial=P['D0']*np.exp(-P['b']/P['C0']),BiT=P['h']*P['R']/P['k'],BiC=P['hm']*P['R']/(P['D0']*np.exp(-P['b']/P['C0'])),mean_C_drop_fraction=(P['C0']-official['mean'][-1,1])/P['C0'],max_center_surface_T=float(np.max(official['data'][:,0,-1]-official['data'][:,0,0])),max_center_surface_C=float(np.max(official['data'][:,1,0]-official['data'][:,1,-1])))
    summary.update(finite_volume_balance=official['balance'],analytical_heat_balance=heat['balance'],balance=max(official['balance'],heat['balance']),temperature_method='Bessel/Duhamel 800 modes at every radius')
    save('summary.json',summary); print(json.dumps(summary,default=serial,indent=2),flush=True)

if __name__=='__main__': main()
