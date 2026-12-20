"""问题二：端面输运影响的独立数值论证（单文件交付版）。

运行：python 端面输运论证_单文件.py
依赖：python -m pip install numpy scipy
已验证环境：Python 3.14.7 / NumPy 2.5.2 / SciPy 1.18.0。

默认执行完整复现实验：平衡态、封闭端面降维检验、制造解收敛检验；
40/80/160 网格二维计算与同网格一维对照；时间步长与端面强度研究；
汇总及原始数组核验。160×160 指每方向划分数，共 161×161 个节点。
完整计算预计需要十几至几十分钟，取决于计算机；细网格需要数 GB 内存。

其他用法：
  python 端面输运论证_单文件.py --mode verify
  python 端面输运论证_单文件.py --mode single --nr 40 --nz 40 --name trial
  python 端面输运论证_单文件.py --mode summarize --output endface_results
  python 端面输运论证_单文件.py --mode audit --output endface_results

默认输出到此脚本同目录的 endface_results，也可用 --output 指定目录。
full 始终重新计算，覆盖该输出目录中同名实验文件；summarize/audit 只读取
该目录内完整实验数据并更新 summary.json/output_audit.json。
只生成 JSON 和 NPZ 数据，不生成图片或论文，不依赖其他项目代码文件。

模型：轴对称半圆柱 0≤r≤R, 0≤z≤L/2；z=0 为中截面。
径向和轴向均采用 1.5 次幂加密网格、界面物性调和平均、全非线性 BDF。
端面换热/传质系数为侧面系数的 end_scale 倍；同一时刻各暴露表面
施加相同环境；材料输运各向同性。这些是情景假设，并非端面实测数据。
内置附件1的241行原始环境观测（t/s, T/℃, C/(kg/kg)），仅计算0—3 h，
不进行长期外推。内置的是输入观测，所有解与统计量均在运行时重新计算。
结论应区分中截面、端面局部与体积平均；不能预设所有端面影响均可忽略。
报告中的最大截面差异是在每60 s、21个径向位置上统计的。

数组约定：二维 final[z,r,field]；mid/end[time,field,radius]；
field=0为温度，field=1为含水率。mean 为控制体积加权平均。
不使用 python -O，以免关闭数值验收断言。
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.sparse import diags, eye, kron

OUT = Path(__file__).resolve().parent / 'endface_results'
VERSION = 'q2-current-power1.5-harmonic'
P = dict(R=.02,L=.25,h=25.,hm=8e-7,T0=28.,C0=2.55,
         rho_dry=650.,rho_slope=128.,cp_dry=1450.,cp_water=2736.,
         k_dry=.21,k_water=.38,D0=2.4e-3,b=.45,E_over_R=3850.)


# 附件1原始观测；不包含任何预先求得的温度场或含水率场。

ENV = np.array([
    [0, 28, 0.01963],
    [60, 28.528, 0.02002],
    [120, 29.192, 0.02053],
    [180, 29.684, 0.021],
    [240, 30.037, 0.02151],
    [300, 30.834, 0.02191],
    [360, 31.293, 0.02233],
    [420, 31.82, 0.02278],
    [480, 32.121, 0.02325],
    [540, 32.73, 0.02377],
    [600, 33.202, 0.02428],
    [660, 33.879, 0.02465],
    [720, 34.268, 0.02506],
    [780, 34.806, 0.02552],
    [840, 35.142, 0.02612],
    [900, 35.524, 0.0266],
    [960, 36.091, 0.02687],
    [1020, 36.354, 0.02732],
    [1080, 37.067, 0.02793],
    [1140, 37.419, 0.02826],
    [1200, 37.882, 0.02891],
    [1260, 38.134, 0.02921],
    [1320, 38.767, 0.02961],
    [1380, 39.125, 0.03029],
    [1440, 39.458, 0.03051],
    [1500, 39.595, 0.03098],
    [1560, 40.061, 0.03137],
    [1620, 40.238, 0.03179],
    [1680, 40.621, 0.03219],
    [1740, 41.166, 0.03262],
    [1800, 41.513, 0.03307],
    [1860, 41.918, 0.03345],
    [1920, 41.952, 0.03403],
    [1980, 42.263, 0.03447],
    [2040, 42.589, 0.03476],
    [2100, 42.745, 0.03513],
    [2160, 42.985, 0.03558],
    [2220, 43.393, 0.03609],
    [2280, 43.534, 0.03646],
    [2340, 43.97, 0.03653],
    [2400, 44.102, 0.03694],
    [2460, 44.503, 0.03731],
    [2520, 44.663, 0.03766],
    [2580, 44.701, 0.03812],
    [2640, 45.138, 0.0384],
    [2700, 45.323, 0.03858],
    [2760, 45.324, 0.03903],
    [2820, 45.462, 0.0394],
    [2880, 45.818, 0.03954],
    [2940, 45.739, 0.04013],
    [3000, 45.93, 0.04011],
    [3060, 45.999, 0.04076],
    [3120, 46.512, 0.0407],
    [3180, 46.602, 0.04128],
    [3240, 46.761, 0.04157],
    [3300, 46.933, 0.04187],
    [3360, 46.912, 0.04205],
    [3420, 47.089, 0.04229],
    [3480, 47.008, 0.04247],
    [3540, 47.111, 0.04277],
    [3600, 47.485, 0.04272],
    [3660, 47.498, 0.04312],
    [3720, 47.646, 0.04333],
    [3780, 47.84, 0.04369],
    [3840, 47.873, 0.04373],
    [3900, 47.926, 0.04389],
    [3960, 48.016, 0.0442],
    [4020, 47.977, 0.04422],
    [4080, 47.926, 0.04435],
    [4140, 48.199, 0.04468],
    [4200, 48.166, 0.04483],
    [4260, 48.331, 0.04491],
    [4320, 48.615, 0.04514],
    [4380, 48.38, 0.0453],
    [4440, 48.357, 0.04543],
    [4500, 48.526, 0.04561],
    [4560, 48.59, 0.04589],
    [4620, 48.825, 0.04585],
    [4680, 48.827, 0.04629],
    [4740, 48.988, 0.04641],
    [4800, 48.979, 0.04633],
    [4860, 48.9, 0.04639],
    [4920, 49.144, 0.0466],
    [4980, 48.87, 0.04687],
    [5040, 48.84, 0.04689],
    [5100, 48.913, 0.04707],
    [5160, 49.261, 0.04705],
    [5220, 49.169, 0.0472],
    [5280, 49.056, 0.04713],
    [5340, 49.257, 0.04744],
    [5400, 49.116, 0.04728],
    [5460, 49.415, 0.0476],
    [5520, 49.321, 0.04777],
    [5580, 49.317, 0.04751],
    [5640, 49.304, 0.04782],
    [5700, 49.492, 0.04765],
    [5760, 49.384, 0.04802],
    [5820, 49.272, 0.04779],
    [5880, 49.31, 0.04827],
    [5940, 49.749, 0.04795],
    [6000, 49.743, 0.04841],
    [6060, 49.66, 0.0484],
    [6120, 49.463, 0.04836],
    [6180, 49.83, 0.04851],
    [6240, 49.753, 0.04858],
    [6300, 49.739, 0.04871],
    [6360, 49.622, 0.04842],
    [6420, 49.55, 0.04864],
    [6480, 49.477, 0.04845],
    [6540, 49.891, 0.04875],
    [6600, 49.683, 0.04858],
    [6660, 49.569, 0.04882],
    [6720, 49.633, 0.04886],
    [6780, 49.781, 0.04885],
    [6840, 49.592, 0.04892],
    [6900, 49.941, 0.04908],
    [6960, 49.902, 0.04913],
    [7020, 49.892, 0.04902],
    [7080, 49.759, 0.04911],
    [7140, 49.865, 0.0493],
    [7200, 49.852, 0.04894],
    [7260, 49.893, 0.04897],
    [7320, 49.619, 0.04898],
    [7380, 49.792, 0.04929],
    [7440, 49.612, 0.0492],
    [7500, 49.845, 0.04941],
    [7560, 49.77, 0.04938],
    [7620, 49.683, 0.04924],
    [7680, 49.669, 0.04954],
    [7740, 49.916, 0.0495],
    [7800, 49.714, 0.04928],
    [7860, 50.095, 0.04935],
    [7920, 49.929, 0.04934],
    [7980, 49.817, 0.04929],
    [8040, 49.943, 0.0493],
    [8100, 49.664, 0.04971],
    [8160, 50.135, 0.04948],
    [8220, 49.902, 0.04947],
    [8280, 50.056, 0.04966],
    [8340, 49.71, 0.04959],
    [8400, 49.915, 0.0498],
    [8460, 49.92, 0.04973],
    [8520, 50.147, 0.0496],
    [8580, 49.967, 0.04956],
    [8640, 49.921, 0.04988],
    [8700, 49.821, 0.04976],
    [8760, 49.856, 0.04989],
    [8820, 49.953, 0.04949],
    [8880, 49.915, 0.04986],
    [8940, 49.708, 0.04977],
    [9000, 50.163, 0.04981],
    [9060, 50.198, 0.05004],
    [9120, 49.82, 0.05009],
    [9180, 50.027, 0.04976],
    [9240, 49.804, 0.04998],
    [9300, 50.086, 0.05016],
    [9360, 49.891, 0.0499],
    [9420, 50.08, 0.04998],
    [9480, 50.113, 0.04997],
    [9540, 50.134, 0.0499],
    [9600, 49.804, 0.05021],
    [9660, 50.208, 0.05014],
    [9720, 49.865, 0.04981],
    [9780, 49.769, 0.05025],
    [9840, 50.027, 0.05019],
    [9900, 49.935, 0.04989],
    [9960, 50.165, 0.05017],
    [10020, 50.154, 0.0498],
    [10080, 49.909, 0.05025],
    [10140, 50.226, 0.05008],
    [10200, 49.895, 0.05008],
    [10260, 50.008, 0.0498],
    [10320, 49.878, 0.0502],
    [10380, 50.218, 0.04976],
    [10440, 49.832, 0.04987],
    [10500, 49.772, 0.04982],
    [10560, 49.968, 0.05014],
    [10620, 50.246, 0.04985],
    [10680, 50.196, 0.05021],
    [10740, 50.124, 0.05008],
    [10800, 50.195, 0.04977],
    [10860, 50.197, 0.04975],
    [10920, 50.009, 0.04978],
    [10980, 49.908, 0.05005],
    [11040, 50.136, 0.05015],
    [11100, 50.081, 0.04987],
    [11160, 49.937, 0.05017],
    [11220, 49.797, 0.04978],
    [11280, 50.123, 0.05015],
    [11340, 49.881, 0.05021],
    [11400, 50.218, 0.05014],
    [11460, 49.87, 0.0501],
    [11520, 49.811, 0.05017],
    [11580, 50.166, 0.04977],
    [11640, 49.827, 0.04985],
    [11700, 49.84, 0.04981],
    [11760, 50.05, 0.05],
    [11820, 50.187, 0.05012],
    [11880, 49.848, 0.05007],
    [11940, 49.905, 0.05018],
    [12000, 50.139, 0.04983],
    [12060, 50.236, 0.05012],
    [12120, 50, 0.04985],
    [12180, 49.822, 0.04989],
    [12240, 49.757, 0.0501],
    [12300, 49.865, 0.05024],
    [12360, 49.816, 0.05006],
    [12420, 50.089, 0.04978],
    [12480, 49.811, 0.05006],
    [12540, 50.003, 0.04977],
    [12600, 50.097, 0.05019],
    [12660, 50.041, 0.0501],
    [12720, 49.85, 0.04984],
    [12780, 50.152, 0.0498],
    [12840, 50.108, 0.04984],
    [12900, 50.119, 0.05024],
    [12960, 49.816, 0.04998],
    [13020, 49.812, 0.05014],
    [13080, 50.214, 0.05007],
    [13140, 49.949, 0.05004],
    [13200, 49.9, 0.04982],
    [13260, 49.994, 0.05022],
    [13320, 50.081, 0.0499],
    [13380, 50.228, 0.05004],
    [13440, 49.893, 0.0501],
    [13500, 50.212, 0.05007],
    [13560, 49.762, 0.05022],
    [13620, 50.028, 0.04982],
    [13680, 50.067, 0.05],
    [13740, 49.803, 0.04995],
    [13800, 49.82, 0.04999],
    [13860, 49.96, 0.04981],
    [13920, 50.233, 0.04982],
    [13980, 50.048, 0.04989],
    [14040, 50.217, 0.0499],
    [14100, 50.152, 0.04996],
    [14160, 49.984, 0.05006],
    [14220, 50.142, 0.05007],
    [14280, 49.759, 0.04996],
    [14340, 49.805, 0.04995],
    [14400, 50.165, 0.04986],
], dtype=float)

def properties(T,C,p=P):
    rho=p['rho_dry']+p['rho_slope']*C
    cp=p['cp_dry']+p['cp_water']*C/(C+1)
    k=p['k_dry']+p['k_water']*C/(C+1)
    D=p['D0']*np.exp(-p['b']/C-p['E_over_R']/(T+273.15))
    B=rho*cp
    Bprime=p['rho_slope']*cp+rho*p['cp_water']/(C+1)**2
    return B,k,D,Bprime

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))

def save(name,data):(OUT/name).write_text(json.dumps(data,ensure_ascii=False,indent=2,default=serial),encoding='utf-8')

# 一维径向对照求解器（沿用问题二现有算法）。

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

def manufactured_radial(r,t,p):
    x=r/p['R'];e=np.exp(-t/1200);T=35+2*e*(1+x*x);C=1.2+.2*e*(1+x*x)
    Tr=4*e*x/p['R'];Cr=.4*e*x/p['R']
    Tt=-2*e*(1+x*x)/1200;Ct=-.2*e*(1+x*x)/1200
    B,k,D,_=properties(T,C,p)
    divT=k*8*e/p['R']**2+p['k_water']/(C+1)**2*Cr*Tr
    divC=D*.8*e/p['R']**2+D*(p['b']/C**2*Cr+p['E_over_R']/(T+273.15)**2*Tr)*Cr
    source=np.column_stack((B*Tt-divT,Ct-divC))
    ambient=np.array([T[-1]+k[-1]*Tr[-1]/p['h'],C[-1]+D[-1]*Cr[-1]/p['hm']])
    return np.column_stack((T,C)),source,ambient

def radial_solve(env=ENV,n=1600,stretch=3.,face_method='harmonic',rtol=1e-9,atol=1e-11,
          max_step=8.,duration=10800.,sample=1.,p=None,diagnostics=True,mms=False,mesh_power=1.5):
    start=time.perf_counter();p=P.copy() if p is None else dict(p);env=np.asarray(env,float)
    if n<3 or stretch<0 or rtol<=0 or atol<=0 or max_step<=0 or sample<=0 or duration<=0:raise ValueError('Invalid solve settings')
    if not mms:
        if env.ndim!=2 or env.shape[1]!=3 or not np.isfinite(env).all():raise ValueError('Invalid environmental array')
        if np.any(np.diff(env[:,0])<=0) or env[0,0]>0 or env[-1,0]<duration:raise ValueError('Observations must strictly increase and cover the interval')
    r,faces,v,dr=make_grid(n,p['R'],stretch,mesh_power);m=n+1;w=v/v.sum();radii=np.linspace(0,p['R'],21)
    if mms:y=manufactured_radial(r,0,p)[0].ravel()
    else:y=np.column_stack((np.full(m,p['T0']),np.full(m,p['C0']))).ravel()
    B0=properties(p['T0'],p['C0'],p)[0];initial=y.reshape(m,2).copy()
    H0=float(w@(properties(initial[:,0],initial[:,1],p)[0]*(initial[:,0]-p['T0']))/B0)
    C0=float(w@initial[:,1])
    def terms(t,z):
        T,C=z.reshape(m,2).T;B,k,D,Bp=properties(T,C,p)
        source=np.zeros((m,2))
        if mms:_,source,(Ta,Ca)=manufactured_radial(r,t,p)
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
    Ta,Ca=manufactured_radial(r,duration,p)[2] if mms else [np.interp(duration,env[:,0],env[:,j]) for j in [1,2]]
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

# 二维轴对称有限圆柱求解器。

def grid(n,length,radial=False):
    x=length*(1-(1-np.linspace(0,1,n+1))**1.5)
    edges=np.r_[0,(x[:-1]+x[1:])/2,length]
    v=np.diff(edges**2)/2 if radial else np.diff(edges)
    return x,v

def harmonic(a,b):return 2*a*b/(a+b)

def manufactured(r,z,t):
    x=r[None,:]/P['R'];y=z[:,None]/(P['L']/2);e=np.exp(-t/1200)
    f=1+x*x+y*y;T=35+2*e*f;C=1.2+.2*e*f
    Tr=np.broadcast_to(4*e*x/P['R'],T.shape);Tz=np.broadcast_to(4*e*y/(P['L']/2),T.shape)
    Cr=Tr/10;Cz=Tz/10;Tt=-2*e*f/1200;Ct=Tt/10
    B,k,D,_=properties(T,C)
    divT=k*e*(8/P['R']**2+4/(P['L']/2)**2)+P['k_water']/(1+C)**2*(Cr*Tr+Cz*Tz)
    divC=D*e*(.8/P['R']**2+.4/(P['L']/2)**2)+D*(P['b']/C**2*(Cr**2+Cz**2)+P['E_over_R']/(T+273.15)**2*(Tr*Cr+Tz*Cz))
    return np.stack((T,C),axis=-1),np.stack((B*Tt-divT,Ct-divC),axis=-1),Tr,Tz,Cr,Cz

def solve(nr=40,nz=40,end_scale=1.,rtol=1e-7,max_step=30.,duration=10800.,sample=60.,mms=False,equilibrium=False,diagnostics=True):
    start=time.perf_counter();R=P['R'];H=P['L']/2
    r,vr=grid(nr,R,True);z,vz=grid(nz,H);wr=vr/vr.sum();wz=vz/vz.sum();w=wz[:,None]*wr[None,:]
    dr=np.diff(r)[None,:];dz=np.diff(z)[:,None];rf=(r[:-1]+r[1:])[None,:]/2
    shape=(nz+1,nr+1,2);N=(nr+1)*(nz+1)
    y=np.broadcast_to([P['T0'],P['C0']],shape).copy()
    if mms:y=manufactured(r,z,0)[0]
    initial=y.copy();y=y.ravel();B0=properties(P['T0'],P['C0'])[0]
    def terms(t,flat):
        T,C=flat.reshape(shape).transpose(2,0,1);B,k,D,Bp=properties(T,C)
        Ta,Ca=(P['T0'],P['C0']) if equilibrium else [np.interp(t,ENV[:,0],ENV[:,j]) for j in [1,2]]
        source=0.
        if mms:
            exact,source,Tr,Tz,Cr,Cz=manufactured(r,z,t);Te,Ce=exact.transpose(2,0,1);_,ke,De,_=properties(Te,Ce)
            sideT=Te[:,-1]+ke[:,-1]*Tr[:,-1]/P['h'];sideC=Ce[:,-1]+De[:,-1]*Cr[:,-1]/P['hm']
            endT=Te[-1]+ke[-1]*Tz[-1]/(end_scale*P['h']);endC=Ce[-1]+De[-1]*Cz[-1]/(end_scale*P['hm'])
        else:sideT=endT=Ta;sideC=endC=Ca
        frT=np.zeros((nz+1,nr+2));frC=np.zeros_like(frT)
        fzT=np.zeros((nz+2,nr+1));fzC=np.zeros_like(fzT)
        frT[:,1:-1]=-rf*harmonic(k[:,:-1],k[:,1:])*np.diff(T,axis=1)/dr
        frC[:,1:-1]=-rf*harmonic(D[:,:-1],D[:,1:])*np.diff(C,axis=1)/dr
        fzT[1:-1]=-harmonic(k[:-1],k[1:])*np.diff(T,axis=0)/dz
        fzC[1:-1]=-harmonic(D[:-1],D[1:])*np.diff(C,axis=0)/dz
        frT[:,-1]=R*P['h']*(T[:,-1]-sideT);frC[:,-1]=R*P['hm']*(C[:,-1]-sideC)
        fzT[-1]=end_scale*P['h']*(T[-1]-endT);fzC[-1]=end_scale*P['hm']*(C[-1]-endC)
        dT=(-np.diff(frT,axis=1)/vr[None,:]-np.diff(fzT,axis=0)/vz[:,None])/B
        dC=-np.diff(frC,axis=1)/vr[None,:]-np.diff(fzC,axis=0)/vz[:,None]
        if mms:dT+=source[:,:,0]/B;dC+=source[:,:,1]
        # Integrated rates: side and two ends, per entire-cylinder volume.
        cs=-wz@frC[:,-1]/vr.sum();ce=-wr@fzC[-1]/H
        heat=(-wz@frT[:,-1]/vr.sum()-wr@fzT[-1]/H)/B0
        correction=np.sum(w*Bp*(T-P['T0'])*dC)/B0
        if mms:cs+=np.sum(w*source[:,:,1]);heat+=np.sum(w*source[:,:,0])/B0
        return np.stack((dT,dC),axis=-1).ravel(),np.array([cs,ce,heat,correction])
    def rhs(t,flat):return terms(t,flat)[0]
    tr=lambda m:diags([np.ones(m-1),np.ones(m),np.ones(m-1)],[-1,0,1],format='csc')
    graph=kron(eye(nz+1),tr(nr+1))+kron(tr(nz+1),eye(nr+1))
    sparse=kron(graph,np.ones((2,2)),format='csc')
    times=np.unique(np.r_[np.arange(0,duration,sample),duration]);means=[];mid=[];end=[];profiles=[]
    rr=np.linspace(0,R,21);cum=np.zeros(4);balances=[];flux_records=[];steps=[];nfev=0
    def observe(flat):
        state=flat.reshape(shape)
        means.append(np.einsum('ij,ijf->f',w,state))
        mid.append(np.array([np.interp(rr,r,state[0,:,f]) for f in range(2)]))
        end.append(np.array([np.interp(rr,r,state[-1,:,f]) for f in range(2)]))
        profiles.append(state[:,0,:].copy())
    observe(y)
    cuts=np.array([0,duration]) if (mms or equilibrium) else np.unique(np.r_[0,ENV[(ENV[:,0]>0)&(ENV[:,0]<duration),0],duration])
    Cinitial=np.sum(w*initial[:,:,1]);Binitial=properties(initial[:,:,0],initial[:,:,1])[0]
    Hinitial=np.sum(w*Binitial*(initial[:,:,0]-P['T0']))/B0
    gx,gw=np.polynomial.legendre.leggauss(3)
    minC=float(initial[:,:,1].min());maxT=float(initial[:,:,0].max());minT=float(initial[:,:,0].min())
    for a,b in zip(cuts[:-1],cuts[1:]):
        sol=solve_ivp(rhs,(a,b),y,method='BDF',rtol=rtol,atol=rtol*.01,max_step=max_step,jac_sparsity=sparse,dense_output=True)
        if not sol.success:raise RuntimeError(sol.message)
        y=sol.y[:,-1].copy();nfev+=sol.nfev;steps.extend(np.diff(sol.t))
        minC=min(minC,float(sol.y[1::2].min()));maxT=max(maxT,float(sol.y[::2].max()));minT=min(minT,float(sol.y[::2].min()))
        for t in times[(times>a)&(times<=b)]:observe(sol.sol(t))
        if diagnostics:
            for lo,hi in zip(sol.t[:-1],sol.t[1:]):
                tq=(lo+hi)/2+(hi-lo)/2*gx
                cum+=(hi-lo)/2*(gw@np.array([terms(t,flat)[1] for t,flat in zip(tq,sol.sol(tq).T)]))
            state=y.reshape(shape);T,C=state.transpose(2,0,1);B=properties(T,C)[0]
            balances.append([b,np.sum(w*C)-Cinitial-cum[0]-cum[1],np.sum(w*B*(T-P['T0']))/B0-Hinitial-cum[2]-cum[3]])
        flux_records.append(np.r_[b,cum])
    final=y.reshape(shape)
    meta=dict(nr=nr,nz=nz,mesh_power=1.5,end_scale=end_scale,rtol=rtol,atol=rtol*.01,max_step=max_step,duration=duration,sample=sample,
        mms=mms,equilibrium=equilibrium,diagnostics=diagnostics,seconds=time.perf_counter()-start,nfev=nfev,accepted_steps=len(steps),
        minC=minC,minT=minT,maxT=maxT,balanceC=max([abs(x[1]) for x in balances],default=0.),balanceH_scaled=max([abs(x[2]) for x in balances],default=0.),
        cumulative_side_C_loss=-cum[0],cumulative_end_C_loss=-cum[1],parameters=P,
        software=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),environment_sha256=hashlib.sha256(ENV.tobytes()).hexdigest())
    return dict(times=times,r=r,z=z,radii=rr,mean=np.array(means),mid=np.array(mid),end=np.array(end),axis_profiles=np.array(profiles),
        final=final,weights=w,balance_records=np.array(balances),flux_records=np.array(flux_records),meta=meta)

def run(name,**kw):
    print('RUN',name,flush=True);s=solve(**kw);meta=s.pop('meta')
    np.savez_compressed(OUT/(name+'.npz'),**s);save(name+'.json',meta)
    print('DONE',name,'seconds',round(meta['seconds'],2),'mean',s['mean'][-1],flush=True)
    s['meta']=meta;return s

# 验证、辅助研究和数值汇总。

def verify_model():
    eq=solve(nr=10,nz=10,duration=120,sample=120,equilibrium=True,rtol=1e-9)
    equilibrium_error=float(np.max(abs(eq['final']-np.array([P['T0'],P['C0']]))))
    assert equilibrium_error<1e-12
    closed=run('closed_check',nr=40,nz=8,end_scale=0.,rtol=1e-8,max_step=15.,sample=60.)
    radial=radial_solve(n=40,mesh_power=1.5,rtol=1e-8,atol=1e-10,max_step=15,sample=60,diagnostics=True)
    error=np.max(abs(closed['mid']-radial['data']),axis=(0,2))
    invariance=float(np.max(abs(closed['final']-closed['final'][0:1])))
    assert np.max(error)<2e-5 and invariance<1e-10
    rows=[];previous=None
    for n in [10,20,40]:
        s=run('mms'+str(n),nr=n,nz=n,duration=600,sample=600,mms=True,rtol=1e-10,max_step=10,diagnostics=True)
        error_mms=np.max(abs(s['final']-manufactured(s['r'],s['z'],600)[0]),axis=(0,1))
        row=dict(n=n,max_error=error_mms)
        if previous is not None:row['order']=np.log2(previous/error_mms)
        rows.append(row);previous=error_mms
    assert np.min(rows[-1]['order'])>1.7
    result=dict(status='PASS',equilibrium_error=equilibrium_error,closed_vs_1D_max_error=error,
        closed_axial_invariance_error=invariance,mms=rows,
        scope='Manufactured nonlinear 2D PDE and exact no-end-flux dimensional reduction; not physical experimental validation.')
    save('verification.json',result);print(result,flush=True)

def supporting_studies():
    for n in [40,80,160]:
        print('RADIAL',n,flush=True)
        s=radial_solve(n=n,rtol=1e-7,atol=1e-9,max_step=30,sample=60,diagnostics=True)
        meta=s.pop('meta');np.savez_compressed(OUT/f'radial{n}.npz',**s);save(f'radial{n}.json',meta)
    for step in [15,7.5]:run('time80_'+str(step),nr=80,nz=80,max_step=step)
    for eta in [.5,2.]:run('eta80_'+str(eta),nr=80,nz=80,end_scale=eta)
    print('SUPPORTING STUDIES DONE',flush=True)

def read(name):return json.loads((OUT/(name+'.json')).read_text(encoding='utf-8'))

def load(name):return dict(np.load(OUT/(name+'.npz')))

def quantities(s,b):
    # Both fields sampled at identical 60-second times and 21 radial positions.
    mid=s['mid']-b['data'];end=s['end']-b['data'];mean=s['mean']-b['mean']
    i=np.arange(30,181,30)
    return dict(mid_max_abs=np.max(abs(mid),axis=(0,2)),end_max_abs=np.max(abs(end),axis=(0,2)),
        mean_max_abs=np.max(abs(mean),axis=0),final_mean=s['mean'][-1],baseline_final_mean=b['mean'][-1],
        final_mean_difference=mean[-1],relative_final_mean_C_percent=100*mean[-1,1]/b['mean'][-1,1],
        extra_drying_percent=-100*mean[-1,1]/(P['C0']-b['mean'][-1,1]),
        table_times_hours=s['times'][i]/3600,table_mid_max_abs=np.max(abs(mid[i]),axis=2),
        table_mean_difference=mean[i],final_end_center=s['final'][-1,0],
        maximum_time_sampling_seconds=60,radial_samples=21)

def summarize_results():
    rows=[];prev=None
    for n in [40,80,160]:
        s=load('grid'+str(n));b=load('radial'+str(n));meta=read('grid'+str(n));m=quantities(s,b)
        row=dict(n=n,metrics=m,balanceC=meta['balanceC'],balanceH_scaled=meta['balanceH_scaled'],seconds=meta['seconds'])
        if prev is not None:row['difference_from_previous']=dict(final_mean=s['mean'][-1]-prev['mean'][-1],
            mid_max_abs=np.max(abs(s['mid']-prev['mid']),axis=(0,2)),end_max_abs=np.max(abs(s['end']-prev['end']),axis=(0,2)))
        rows.append(row);prev=s
    final=load('grid160');baseline=load('radial160');meta=read('grid160')
    temporal=[];prev=load('grid80')
    for key in ['time80_15','time80_7.5']:
        s=load(key)
        temporal.append(dict(max_step=read(key)['max_step'],max_mean_difference=np.max(abs(s['mean']-prev['mean']),axis=0),
            max_mid_difference=np.max(abs(s['mid']-prev['mid']),axis=(0,2)),
            max_final_field_difference=np.max(abs(s['final']-prev['final']),axis=(0,1))))
        prev=s
    strengths=[]
    for key in ['eta80_0.5','grid80','eta80_2.0']:
        s=load(key);m=read(key);strengths.append(dict(end_scale=m['end_scale'],metrics=quantities(s,load('radial80')),
            end_loss_share_percent=100*m['cumulative_end_C_loss']/(m['cumulative_end_C_loss']+m['cumulative_side_C_loss'])))
    v=read('verification')
    assert v['status']=='PASS'
    assert max(row['balanceC'] for row in rows)<2e-6
    assert max(row['balanceH_scaled'] for row in rows)<1e-4
    assert abs(rows[-1]['difference_from_previous']['final_mean'][1])<1e-4
    assert np.max(temporal[-1]['max_final_field_difference'])<1e-4
    fluxshare=100*meta['cumulative_end_C_loss']/(meta['cumulative_end_C_loss']+meta['cumulative_side_C_loss'])
    summary=dict(status='PASS',geometry=dict(R=P['R'],L=P['L'],half_length=P['L']/2,end_to_side_area_ratio=P['R']/P['L'],
        end_fraction_total_area=P['R']/(P['L']+P['R']),axial_to_radial_operator_factor=(2*P['R']/P['L'])**2),
        final=rows[-1]['metrics'],grid=rows,temporal=temporal,end_strengths=strengths,verification=v,
        end_loss_share_percent=fluxshare,final_meta=meta,
        limitation='Isotropic appendix-3 Q2 scenario, identical observed ambient on exposed surfaces; 0-3 hours only. End-local and bulk effects must not be called uniformly negligible. Maximum differences refer to 60s x 21-radius samples.',
        numerical_mean_C_uncertainty_indicator=abs(rows[-1]['difference_from_previous']['final_mean'][1]))
    save('summary.json',summary)
    print('中截面最大差 [温度, 含水率]:', summary['final']['mid_max_abs'], flush=True)
    print('3 h平均含水率相对变化 (%):', summary['final']['relative_final_mean_C_percent'], flush=True)
    print('端面累计水分通量占比 (%):', summary['end_loss_share_percent'], flush=True)
    return summary


def audit_saved_results():
    summary=json.loads((OUT/'summary.json').read_text(encoding='utf-8'))
    s=np.load(OUT/'grid160.npz');m=json.loads((OUT/'grid160.json').read_text(encoding='utf-8'))
    r,z=s['r'],s['z'];R,H=r[-1],z[-1]
    vr=np.diff(np.r_[0,(r[:-1]+r[1:])/2,R]**2)/2
    vz=np.diff(np.r_[0,(z[:-1]+z[1:])/2,H])
    w=vz[:,None]*vr[None,:];w/=w.sum()
    final=s['final'];mean=np.einsum('ij,ijf->f',w,final)
    assert np.max(abs(mean-s['mean'][-1]))<1e-12
    assert final[:,:,1].min()>0 and final[:,:,1].max()<2.55
    assert s['axis_profiles'][:,:,1].min()>0 and s['axis_profiles'][:,:,1].max()<=2.55+1e-10
    flux=s['flux_records'][-1]
    c_residual=float(mean[1]-2.55-flux[1]-flux[2])
    assert abs(c_residual)<2e-6
    assert abs(c_residual-s['balance_records'][-1,1])<1e-12
    share=100*flux[2]/(flux[1]+flux[2]);assert abs(share-summary['end_loss_share_percent'])<1e-12
    assert R==.02 and H==.125
    # Recover all reported mid-plane/mean metrics independently from raw arrays.
    b=np.load(OUT/'radial160.npz');mid=np.max(abs(s['mid']-b['data']),axis=(0,2))
    assert np.array_equal(mid,np.array(summary['final']['mid_max_abs']))
    rel=100*(mean[1]-b['mean'][-1,1])/b['mean'][-1,1]
    assert abs(rel-summary['final']['relative_final_mean_C_percent'])<1e-10
    result=dict(status='PASS',independent_mean=mean.tolist(),independent_final_C_balance_residual=c_residual,
        independent_end_flux_share_percent=float(share),relative_mean_C_change_percent=float(rel),
        mid_max_error=mid.tolist(),finite_positive_fields=True,
        scope='Saved-array reconstruction, not experimental validation.')
    (OUT/'output_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mode', choices=['full', 'verify', 'single', 'summarize', 'audit'], default='full')
    parser.add_argument('--output', type=Path, default=OUT, help='JSON/NPZ输出目录')
    parser.add_argument('--nr', type=int, default=40, help='single模式径向划分数')
    parser.add_argument('--nz', type=int, default=40, help='single模式轴向划分数')
    parser.add_argument('--end-scale', type=float, default=1., help='single模式端面系数倍数')
    parser.add_argument('--name', default='trial', help='single模式输出文件名（不含后缀）')
    args = parser.parse_args()
    if not __debug__:
        parser.error('请勿使用 python -O：数值验收依赖断言。')
    if args.nr < 3 or args.nz < 3 or not np.isfinite(args.end_scale) or args.end_scale < 0:
        parser.error('网格划分数须≥3，端面系数倍数须有限且非负。')
    if not args.name or any(c in args.name for c in '/\\:*?"<>|') or args.name in ['.', '..']:
        parser.error('--name 须为有效的不含路径的文件名。')
    OUT = args.output.expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    print('输出目录:', OUT, flush=True)
    if args.mode == 'full':
        start = time.perf_counter()
        verify_model()
        for n in [40, 80, 160]:
            run('grid' + str(n), nr=n, nz=n)
        supporting_studies()
        summarize_results()
        audit_saved_results()
        print('全部实验与核验完成；总耗时 (s):', round(time.perf_counter() - start, 2), flush=True)
    elif args.mode == 'verify':
        verify_model()
    elif args.mode == 'single':
        run(args.name, nr=args.nr, nz=args.nz, end_scale=args.end_scale)
    elif args.mode == 'summarize':
        summarize_results()
        audit_saved_results()
    elif args.mode == 'audit':
        audit_saved_results()


if __name__ == '__main__':
    main()

