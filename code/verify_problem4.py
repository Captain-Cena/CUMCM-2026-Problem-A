"""Q4 的数值极限检验，以及独立的 NPZ/XLSX 一致性检查。

输出验证过程不调用正向求解器。封闭区域极限采用 `Solver` 进行计算；移动 Bessel 模态则使用独立的标量实现。

"""
import argparse,json
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import j0,j1
from scipy.sparse import diags
from openpyxl import load_workbook
from problem4 import Solver,P,ROOT,OUT,save

def limits():
    rows=[]
    for n in [40,80,160]:
        x=np.linspace(0,1,n+1);edges=np.r_[0,(x[:-1]+x[1:])/2,1]
        vol=np.diff(edges**2)/2;D=1e-8;R0=.02;gamma=1e-5;lam=1.5;stop=4000
        def rhs(t,c):
            R=R0*np.exp(-gamma*t)
            flux=np.r_[0,-edges[1:-1]*D*np.diff(c)/np.diff(x),D*lam*j1(lam)/j0(lam)*c[-1]]
            return -np.diff(flux)/(R*R*vol)
        sol=solve_ivp(rhs,[0,stop],j0(lam*x),method='BDF',rtol=1e-11,atol=1e-13,max_step=10,
                      jac_sparsity=diags([np.ones(n),np.ones(n+1),np.ones(n)],[-1,0,1]))
        exact=j0(lam*x)*np.exp(-D*lam**2/(2*gamma*R0**2)*np.expm1(2*gamma*stop))
        rows.append(dict(n=n,max_error=float(np.max(abs(sol.y[:,-1]-exact))),success=sol.success))
    assert all(rows[i+1]['max_error']<.3*rows[i]['max_error'] for i in range(2))
    p=dict(P,h=0.,hm=0.);s=Solver(n=80,p=p).solve(stop_at=7200)
    closed=dict(maxC_error=float(np.max(abs(s['data_norm'][:,1]-P['C0']))),
                maxT_error=float(np.max(abs(s['data_norm'][:,0]-P['T0']))),
                radius_ratio=float(s['radii'][-1]/s['radii'][0]))
    assert closed['maxC_error']<1e-11 and closed['maxT_error']<1e-11
    save('limits.json',dict(moving_bessel=rows,closed_material=closed))

def outputs(excel=False):
    checked={}
    for name in ['solution','latent_solution']:
        z=np.load(OUT/(name+'.npz'));m=json.loads((OUT/(name+'.json')).read_text())
        t=z['times'];r=z['radii'];c=z['data_abs'][:,1];rn=z['rabs']
        assert np.all(np.diff(t)>0) and np.allclose(t[:-1],np.arange(len(t)-1)*60)
        outside=rn[None,:]>r[:,None]+1e-14
        assert np.array_equal(np.isnan(c),outside)
        assert c[~outside].min()>0 and m['final_max_C']<.15
        assert m['bracket_seconds'][1]-m['bracket_seconds'][0]<=1e-4
        assert m['minC']>0 and m['center_is_max'] and m['max_outward_rise']<1e-10
        x=z['grid_x'];state=z['full_final'];T,C=state[::2],state[1::2];R=r[-1]
        # Independent nonuniform 3-point physical surface derivative.
        h0,h1=np.diff(x[-3:])*R
        w=np.array([h1/(h0*(h0+h1)),-(h0+h1)/(h0*h1),(h0+2*h1)/(h1*(h0+h1))])
        D=4.2e-4*np.exp(-.30/C[-1]-3850/(T[-1]+273.15));k=.12+.20*C[-1]/(1+C[-1])
        Ta,Ca=m['plateau'];qC=8e-7*(C[-1]-Ca)
        rd=(760+90*2.55)/3.55*(.02/R)**2
        qT=25*(T[-1]-Ta)+(2503000-2386*T[-1])*rd*qC*int(m['latent'])
        boundary=[float(-D*(w@C[-3:])-qC),float(-k*(w@T[-3:])-qT)]
        implied_dry_mass=np.pi*.25*R*R*np.dot(z['weights'],(760+90*C)/(1+C))
        checked[name]=dict(rows=len(t),last_seconds=float(t[-1]),outside_blank_cells=int(outside.sum()),
                           boundary_residual=boundary,empirical_density_implied_dry_mass=implied_dry_mass,
                           conserved_dry_mass=m['dry_mass_kg'],mass_relative_residual=m['mass_relative_residual'],
                           heat_residual_K=m['heat_residual_K'])
        assert abs(boundary[0])<1e-10 and abs(boundary[1])<1e-3
        assert m['mass_relative_residual']<1e-6 and m['heat_residual_K']<1e-4
        if excel:
            f=ROOT/('result4.xlsx' if name=='solution' else 'result4_latent.xlsx')
            wb=load_workbook(f,read_only=True,data_only=True);ws=wb['Sheet1'];rows=list(ws.values)
            assert len(rows)==len(t)+1
            assert np.allclose(np.array(rows[0][1:22],float),np.arange(21)/10)
            assert rows[0][22]=='药材表面'
            actual=np.array([[np.nan if a is None else a for a in row[1:22]] for row in rows[1:]],float)
            assert np.allclose([row[22] for row in rows[1:]],np.round(z['surface'][:,1],4),atol=1e-12)
            assert np.array_equal(np.isnan(actual),outside)
            assert np.allclose(actual[~outside],np.round(c[~outside],4),atol=1e-12)
            assert np.allclose([row[0] for row in rows[1:]],t,rtol=0,atol=1e-7)
            sr=np.array([row[:3] for row in list(wb['半径与表面'].values)[1:]],float)
            assert np.allclose(sr[:,1],r*100,atol=1e-8)
            assert np.allclose(sr[:,2],np.round(z['surface'][:,1],4),atol=1e-12)
            wb.close();checked[name]['excel_all_cells']=True
    save('verification.json',checked);print(json.dumps(checked,ensure_ascii=False,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--limits',action='store_true');ap.add_argument('--excel',action='store_true');a=ap.parse_args()
    if a.limits:limits()
    else:outputs(a.excel)
