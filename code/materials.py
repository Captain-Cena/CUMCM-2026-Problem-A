"""Shared Q2/Q3 appendix-3 constants and nonlinear properties (unchanged)."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ENV=np.array(json.loads((ROOT/"results/environment.json").read_text(encoding="utf-8")))
P=dict(R=.02,L=.25,h=25.,hm=8e-7,T0=28.,C0=2.55,
       rho_dry=650.,rho_slope=128.,cp_dry=1450.,cp_water=2736.,
       k_dry=.21,k_water=.38,D0=2.4e-3,b=.45,E_over_R=3850.)

def properties(T,C,p=P):
    rho=p['rho_dry']+p['rho_slope']*C
    cp=p['cp_dry']+p['cp_water']*C/(C+1)
    k=p['k_dry']+p['k_water']*C/(C+1)
    D=p['D0']*np.exp(-p['b']/C-p['E_over_R']/(T+273.15))
    B=rho*cp
    Bprime=p['rho_slope']*cp+rho*p['cp_water']/(C+1)**2
    return B,k,D,Bprime

