"""生成 Q4 的表 6、全精度报告输入数据以及电子表格矩阵。
"""
import json,numpy as np
from problem4 import OUT,save

def load(name):return np.load(OUT/(name+'.npz')),json.loads((OUT/(name+'.json')).read_text())

def main():
    summary={};tables={};convergence=[]
    for name in ['solution','latent_solution']:
        z,m=load(name);summary[name]=m
        rows=[]
        for h in [*np.arange(6,m['root_hours'],6),m['root_hours']]:
            i=len(z['times'])-1 if h==m['root_hours'] else int(np.flatnonzero(abs(z['times']-h*3600)<1e-6)[0])
            R=z['radii'][i];pts=np.arange(0,R-1e-10,.005)
            cs=[float(z['data_abs'][i,1,int(round(r/.001))]) for r in pts]
            rows.append(dict(time_h=float(z['times'][i]/3600),positions_cm=list(pts*100)+[float(R*100)],
                             moisture=cs+[float(z['surface'][i,1])]))
        tables[name]=rows
        excel=[]
        for t,c in zip(z['times'],z['data_abs'][:,1]):excel.append([float(t)]+[None if np.isnan(v) else round(float(v),4) for v in c])
        save(name+'_excel.json',dict(data=excel,surface=[[float(t),float(r*100),round(float(v),4)] for t,r,v in zip(z['times'],z['radii'],z['surface'][:,1])]))
    for prefix in ['main','latent']:
        prev=None
        for n in [200,400,800,1600]:
            z,m=load(f'{prefix}_n{n}');row=dict(model=prefix,n=n,hours=m['root_hours'])
            if prev is not None:
                zz,mm=prev;k=min(len(z['times']),len(zz['times']))-1
                row.update(delta_h=m['root_hours']-mm['root_hours'],max_C=float(np.max(abs(z['data_norm'][:k,1]-zz['data_norm'][:k,1]))),
                           max_T=float(np.max(abs(z['data_norm'][:k,0]-zz['data_norm'][:k,0]))))
            convergence.append(row);prev=(z,m)
    time_rows=[]
    for prefix in ['main','latent']:
        z0,m0=load(prefix+'_n800')
        for scale,name in [(1,prefix+'_n800'),(.5,prefix+'_time0.5'),(.25,prefix+'_time0.25')]:
            z,m=load(name);k=min(len(z['times']),len(z0['times']))-1
            time_rows.append(dict(model=prefix,scale=scale,hours=m['root_hours'],delta_h=m['root_hours']-m0['root_hours'],
                                 max_C=float(np.max(abs(z['data_norm'][:k,1]-z0['data_norm'][:k,1]))),max_T=float(np.max(abs(z['data_norm'][:k,0]-z0['data_norm'][:k,0])))))
    summary.update(latent_delay_h=summary['latent_solution']['root_hours']-summary['solution']['root_hours'])
    summary['latent_delay_percent']=100*summary['latent_delay_h']/summary['solution']['root_hours']
    summary['grid_convergence']=convergence;summary['time_convergence']=time_rows
    summary['scenarios']=json.loads((OUT/'scenarios.json').read_text())
    save('summary.json',summary);save('table6.json',tables)
    print('main',summary['solution']['root_hours'],'latent',summary['latent_solution']['root_hours'],'delay',summary['latent_delay_h'])

if __name__=='__main__':main()
