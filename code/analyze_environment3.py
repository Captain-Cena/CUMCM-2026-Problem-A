"""Data-based stationary-plateau extrapolation and paired block bootstrap."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import linregress
ROOT=Path(__file__).resolve().parents[1];O=ROOT/'results/problem3';O.mkdir(parents=True,exist_ok=True)
a=np.array(json.loads((ROOT/'results/environment.json').read_text(encoding='utf-8')))
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def save(n,x):(O/n).write_text(json.dumps(x,default=serial,ensure_ascii=False,indent=2),encoding='utf-8')
def acf(z,k):return np.corrcoef(z[:-k],z[k:])[0,1]
windows=[]
for start in [1.,2.,2.5,3.,3.5]:
    z=a[a[:,0]>=start*3600];stats=[]
    for j in [1,2]:
        fit=linregress(z[:,0]/3600,z[:,j])
        stats.append(dict(mean=z[:,j].mean(),sd=z[:,j].std(ddof=1),slope_per_hour=fit.slope,
                          slope_p_naive=fit.pvalue,acf_lags_1_5=[acf(z[:,j],k) for k in range(1,6)]))
    windows.append(dict(start_hour=start,n=len(z),statistics=stats))
# Candidate windows ending strictly before the final hour. Honest holdout
# evaluates extrapolation for both a constant plateau and a fitted linear trend.
holdout=a[a[:,0]>=10800];selection=[]
for start in [1.,2.,2.5]:
    train=a[(a[:,0]>=3600*start)&(a[:,0]<10800)]
    mean=train[:,1:].mean(0);linear=[];slopes=[]
    for j in [1,2]:
        fit=linregress(train[:,0]/3600,train[:,j]);linear.append(fit.intercept+fit.slope*holdout[:,0]/3600);slopes.append(fit.slope)
    selection.append(dict(train_start_hour=start,train_end_exclusive_hour=3.,holdout_hours=[3.,4.],n_train=len(train),
                          constant_estimate=mean,constant_rmse=np.sqrt(np.mean((holdout[:,1:]-mean)**2,axis=0)),
                          linear_rmse=np.sqrt(np.mean((holdout[:,1:]-np.array(linear).T)**2,axis=0)),linear_slopes_per_hour=slopes))
tail=a[a[:,0]>=10800,1:];center=tail.mean(0)
rng=np.random.default_rng(2026091103)
boot={};draws=[]
for block in [1,5,10,15]:
    starts=rng.integers(0,len(tail),size=(4096,int(np.ceil(len(tail)/block))))
    index=(starts[:,:,None]+np.arange(block)[None,None,:])%len(tail)
    sample=tail[index.reshape(4096,-1)[:,:len(tail)]].mean(1)
    boot[str(block)]=dict(mean_quantiles=np.quantile(sample,[.025,.5,.975],axis=0),replicates=4096)
    if block==5:draws=sample[:512]
np.savez_compressed(O/'bootstrap_plateaus.npz',plateaus=draws,tail=tail)
save('environment_analysis.json',dict(windows=windows,holdout=selection,plateau=center,
    bootstrap=boot,seed=2026091103,selected_block_minutes=5,selected_replicates=512,
    paired_correlation=np.corrcoef(tail.T)[0,1],
    protocol='Preserve measured 0–4h environment; thereafter fit a stationary mean using final 61 points and transition over 60s. Circular paired block bootstrap of the plateau mean; material parameters fixed. Interval conditional on stationarity/extrapolation model, not a full prediction interval.',
    selection_rationale='Compare warm-up and late-window forecasts on the final-hour holdout; inspect plateau stability. Classical regression p-values are descriptive only under serial dependence.'))
print(json.dumps(dict(holdout=selection,plateau=center,bootstrap=boot,correlation=np.corrcoef(tail.T)[0,1]),default=serial,ensure_ascii=False,indent=2))
