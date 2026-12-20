"""Q4 蒙特卡洛分析的统计汇总、独立记录验证、图像生成与报告编制。

读取已保存的模拟结果；不导入或调用求解器。根据 XLSX 文件重新生成随机抽样数据。

"""
from pathlib import Path
import os,json,hashlib
import numpy as np
from openpyxl import load_workbook
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/problem4_monte_carlo'
FIG=ROOT/'figures/problem4_monte_carlo';FIG.mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'tmp/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(name):return json.loads((OUT/name).read_text(encoding='utf-8'))
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def save(name,z):(OUT/name).write_text(json.dumps(z,ensure_ascii=False,indent=2,default=serial,allow_nan=False),encoding='utf-8')

def main():
    raw=read('monte_carlo_raw.json');checks=read('numerical_checks.json');protocol=read('sampling_protocol.json')
    cache=read('cache.json')
    assert all(z['minC']>0 and z['minT']>0 for z in cache['checkpoints'].values())
    assert len(raw)==512 and [r['replicate'] for r in raw]==list(range(512))
    wb=load_workbook(ROOT/'附件/附件1.xlsx',read_only=True,data_only=True)
    env=np.asarray(list(wb.active.values)[1:],float);wb.close()
    tail=env[env[:,0]>=10800,1:];rng=np.random.default_rng(2026091103)
    for block in [1,5,10,15]:
        starts=rng.integers(len(tail),size=(4096,int(np.ceil(len(tail)/block))))
        idx=((starts[:,:,None]+np.arange(block))%len(tail)).reshape(4096,-1)[:,:len(tail)]
        if block==5:expected=tail[idx].mean(axis=1)[:512]
    draws=np.array([r['plateau'] for r in raw]);assert np.array_equal(draws,expected)
    assert np.array_equal(draws,np.load(ROOT/'results/problem3/bootstrap_plateaus.npz')['plateaus'])
    fields={label:np.array([r[label]['root_hours'] for r in raw]) for label in ['main','latent']}
    fields['delay']=fields['latent']-fields['main']
    audit={};all_errors=[]
    for label in ['main','latent']:
        for r in raw:
            z=r[label];lo,hi=z['bracket_seconds'];assert 0<hi-lo<=1e-4
            assert abs((lo+hi)/2-z['root_hours']*3600)<1e-7
            assert z['strict_stop_seconds']==hi and z['final_max_C']<.15
            assert z['minC']>0 and z['minT_after4h']>0 and z['center_excess']<1e-8
            h=z['bisection'][-1];last=[h[0],h[2]] if h[3]<0 else [h[2],h[1]]
            assert last==[lo,hi]
        audit[label]=dict(all_positive_C=True,all_positive_T_after4h=True,all_strictly_below_threshold=True,
            common_checkpoint_minT=cache['checkpoints'][str(label=='latent')]['minT'],
            all_full_field_bisections_consistent=True,min_C=min(r[label]['minC'] for r in raw),
            min_T_after4h=min(r[label]['minT_after4h'] for r in raw),
            max_center_excess=max(r[label]['center_excess'] for r in raw),
            max_flux_identity_relative_error=max(r[label]['final_water_flux_identity_relative_error'] for r in raw),
            max_bisection_width_s=max(np.diff(r[label]['bracket_seconds'])[0] for r in raw),
            solver_seconds_sum=sum(r[label]['seconds'] for r in raw))
        for c in checks['extremes']:
            if c['model']==label:
                assert c['n800_hours']==fields[label][c['replicate']]
                error=(c['n1600']['root_hours']-c['n800_hours'])*3600
                assert abs(error-c['difference_seconds'])<1e-7
                assert abs(error)<.5
                all_errors.append(abs(error))
    rng=np.random.default_rng(2026091104)
    indices=rng.integers(0,512,size=(2000,512));stats={}
    for label,v in fields.items():
        endpoints=np.quantile(v[indices],[.025,.975],axis=1)
        q=np.quantile(v,[.025,.5,.975])
        stats[label]=dict(mean_h=v.mean(),sd_h=v.std(ddof=1),quantiles_h=q,
            interval_width_minutes=(q[2]-q[0])*60,range_h=[v.min(),v.max()],
            quantile_MC_se_h=np.std(endpoints,axis=1,ddof=1),
            convergence=[dict(samples=n,quantiles_h=np.quantile(v[:n],[.025,.5,.975])) for n in [128,256,512]],
            correlation_with_plateau_T=float(np.corrcoef(v,draws[:,0])[0,1]),
            correlation_with_plateau_Ca=float(np.corrcoef(v,draws[:,1])[0,1]))
    q3=np.array(json.loads((ROOT/'results/problem3/monte_carlo_raw.json').read_text()))[:,1]
    q3q=np.quantile(q3,[.025,.5,.975])
    report=dict(samples=512,full_PDE_tail_solves=1024,protocol=protocol,statistics=stats,
        q3_comparison=dict(quantiles_h=q3q,interval_width_minutes=(q3q[2]-q3q[0])*60),
        all_paired_latent_delays_positive=bool(np.all(fields['delay']>0)),
        numerical_extreme_max_difference_seconds=max(all_errors),checks=audit,
        numerical_checks=checks,
        scope='95% percentile intervals conditional on stationary future means, final-hour block-bootstrap protocol, fixed radius and material parameters. Paired delay is computed replicate-by-replicate, not by subtracting interval endpoints.')
    save('monte_carlo_summary.json',report)
    save('verification.json',dict(status='PASS',unique_complete_512_ids=True,
        draws_regenerated_from_original_xlsx=True,draws_identical_to_q3=True,
        model_checks=audit,all_extreme_grid_checks_below_half_second=True,
        source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in
            ['code/problem4.py','code/monte_carlo_problem4.py','附件/附件1.xlsx','附件/附件2.xlsx']},
        limitation='Independent statistical and record audit; shares stored PDE outputs, not an independent reimplementation of PDE physics.'))
    np.savez_compressed(OUT/'plot_data.npz',plateaus=draws,**fields)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei'],'axes.unicode_minus':False,
        'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#287d8e','#bf6636','#665191'];labels=['无潜热达标时间 / h','含潜热达标时间 / h','配对潜热时长增量 / h']
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,(key,v),col,label in zip(axs,fields.items(),colors,labels):
        lo,med,hi=stats[key]['quantiles_h']
        ax.hist(v,bins=23,color=col,alpha=.8,edgecolor='white')
        ax.axvspan(lo,hi,color=col,alpha=.09)
        ax.axvline(lo,color=col,ls='--',lw=1,label='95%条件百分位区间')
        ax.axvline(hi,color=col,ls='--',lw=1)
        ax.axvline(med,color='#333333',lw=1,label='中位数')
        ax.set(xlabel=label,ylabel='频数');ax.ticklabel_format(useOffset=False,axis='x')
        ax.legend(fontsize=8);ax.grid(axis='y',alpha=.15)
    for ext in ['pdf','png']:fig.savefig(FIG/('distributions.'+ext),dpi=170)
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
    for ax,key,col in zip(axs,['main','latent'],colors):
        sc=ax.scatter(draws[:,0],(fields[key]-np.median(fields[key]))*60,c=draws[:,1],s=13,cmap='viridis',alpha=.75)
        ax.set(xlabel='抽样温度平台 / ℃',ylabel=('无潜热' if key=='main' else '含潜热')+'时长相对中位数偏移 / min')
        ax.grid(alpha=.15);fig.colorbar(sc,ax=ax,label='抽样湿度平台 / (kg/kg)')
    for ext in ['pdf','png']:fig.savefig(FIG/('plateau_response.'+ext),dpi=170)
    plt.close(fig)
    lines=['# 问题四平台外推蒙特卡洛分析','',
        '沿用问题三方案，直接从原附件重生成并核对完全相同的512组平台值。每组分别求解无潜热与d潜热模型，共1024次完整非线性PDE续算；没有使用代理模型或冻结物性。正式基准解、题给参数及附件2半径曲线保持不变。','',
        '## 抽样与适用范围','',
        '对3—4 h的61对温度/湿度观测作5分钟循环块Bootstrap，同一块索引同时用于温度和湿度；保留二者配对关系和块内时间依赖。种子2026091103；按问题三先后生成1/5/10/15分钟块的原随机数消费顺序，取5分钟块4096次估计中的前512组。前4 h固定，4 h后在60 s内衔接到抽样平台均值，并维持该平台。','',
        '**95%条件百分位区间只描述在未来平稳平台假设下，最后一小时估计平台均值的不确定性。它不包含未来长期漂移、设备状态、物性、收缩曲线、潜热闭合或其他结构误差，不能称为真实干燥时间的完整95%预测区间。**','',
        '## 数值结果','',
        '| 量 | 均值/h | 标准差/h | 中位数/h | 2.5%/h | 97.5%/h | 区间宽度/min |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,label in [('main','无潜热'),('latent','含潜热'),('delay','逐组潜热增量')]:
        z=stats[key];q=z['quantiles_h']
        lines.append(f"| {label} | {z['mean_h']:.6f} | {z['sd_h']:.6f} | {q[1]:.6f} | {q[0]:.6f} | {q[2]:.6f} | {z['interval_width_minutes']:.4f} |")
    lines.extend(['',f"问题三同批平台输入的95%区间为[{q3q[0]:.6f}, {q3q[2]:.6f}] h，宽{(q3q[2]-q3q[0])*60:.4f} min。该比较用于衡量平台传播敏感度，不把不同问题的模型差异归因于随机误差。",
        '', '潜热增量对同一抽样输入逐组相减后统计，不能用两组独立区间端点相减代替。全部512组增量为正；这是当前条件模型的结果，不证明真实潜热效应大小。','',
        '## 样本稳定性与蒙特卡洛误差','',
        '| 量 | 样本数 | 2.5%/h | 中位数/h | 97.5%/h |','|---|---:|---:|---:|---:|'])
    for key,label in [('main','无潜热'),('latent','含潜热'),('delay','潜热增量')]:
        for c in stats[key]['convergence']:
            q=c['quantiles_h'];lines.append(f"| {label} | {c['samples']} | {q[0]:.6f} | {q[1]:.6f} | {q[2]:.6f} |")
    lines.append('')
    for key,label in [('main','无潜热'),('latent','含潜热'),('delay','潜热增量')]:
        se=stats[key]['quantile_MC_se_h']
        lines.append(f"\n{label}区间下/上端点的蒙特卡洛标准误为{se[0]*60:.4f}/{se[1]*60:.4f} min，基于2000次样本重采样（种子2026091104）。这描述有限512次模拟对分位数估计的影响。\n")
    lines.extend(['## 数值与可复核性检查','',
        '每个模型分别生成其0—4 h检查点，续算起点状态与平台无关。每组在800层网格上使用BDF、rtol=2e-8、atol=2e-10，时间上限8/60/600 s；保留实际半径斜率改变时刻的分段。终点使用全场最大含水率并二分至≤1e-4 s，保存严格达标上端点。','',
        f"两模型各取最短与最长3个样本，使用1600层重算，最大时长差{max(all_errors):.6f} s。此前正式模型已有200/400/800/1600空间收敛和两次步长上限缩小的验证，本次补充随机区间两端的局部精度检查。",'',
        '| 模型 | 0起算与4h续算差/s | 步长1→0.5差/s | 步长1→0.25差/s | 全程水质量相对残差 |','|---|---:|---:|---:|---:|'])
    for b in checks['baselines']:
        base=b['mc_baseline']['root_hours'];err=[(v['root_hours']-base)*3600 for v in b['tighter_steps']]
        lines.append(f"| {b['model']} | {b['restart_difference_s']:.6g} | {err[0]:.6g} | {err[1]:.6g} | {b['full_from0']['mass_relative_residual']:.3e} |")
    lines.extend(['',
        '所有抽样场的记录均通过含水率正值、4 h后温度正值、中心最大值检查及全场严格达标验证。前4 h温度由各自公共检查点过程确定：正式d潜热模型初期保持正温。逐样本保存终态水通量离散恒等式；完整时间积分守恒检查在两套基准全程计算中执行，不能把逐样本终态恒等式说成全部样本全时段积分验证。','',
        '独立汇总入口不导入求解器，从原XLSX重建随机样本，核对512个唯一序号、配对输入、二分日志、时长、严格阈值及网格比较，再重新计算全部统计。它仍依赖保存的PDE输出，不是第二种物理方程实现。','',
        '## 图表与文件','',
        '- `figures/problem4_monte_carlo/distributions.pdf`：两模型时长及逐组潜热增量分布。',
        '- `figures/problem4_monte_carlo/plateau_response.pdf`：平台输入与时长偏移的联合响应；相关图不作独立因果归因。',
        '- `results/problem4_monte_carlo/bootstrap_plateaus.npz`：精确配对的512组输入。',
        '- `monte_carlo_raw.json`：每组两个PDE的时长、终点区间、二分日志、状态检查与求解成本。',
        '- `monte_carlo_summary.json`、`numerical_checks.json`、`verification.json`：统计与验证证据。',
        '- `plot_data.npz`：全部图表的直接数据。','',
        '## 复现命令','',
        '```powershell',
        "& 'D:/Python314/python.exe' code/monte_carlo_problem4.py",
        "& 'D:/Python314/python.exe' code/monte_carlo_problem4.py --stage checks",
        "& 'D:/Python314/python.exe' code/summarize_monte_carlo_problem4.py",
        '```','',
        '首个命令支持相同输入、代码和检查点指纹下的断点续算。新目录中检查点从原附件重新生成；问题三已有平台样本用于一致性核对。独立输出目录不覆盖正式基准表格。'])
    (ROOT/'reports/PROBLEM4_MONTE_CARLO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(statistics=stats,numerical_max_difference_seconds=max(all_errors),verification='PASS'),ensure_ascii=False,default=serial,indent=2))

if __name__=='__main__':main()
