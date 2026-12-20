"""Bessel/Duhamel solution of constant-coefficient radial diffusion.

Infinite series is the analytical solution; finite mode counts and numerically
located eigenvalues are controlled approximations. Time integration is exact
for the supplied piecewise-linear ambient input, with no ODE time stepping.
Boundary: -a*u_r(R,t) = beta*(u(R,t)-ambient(t)).
"""
import numpy as np
from scipy.special import j0, j1, jn_zeros
from scipy.optimize import brentq


def radial_series(a, beta, radius, initial, knots, values, times, radii, modes=800):
    knots=np.asarray(knots,dtype=float); values=np.asarray(values,dtype=float)
    times=np.asarray(times,dtype=float); radii=np.asarray(radii,dtype=float)
    if a<=0 or beta<=0 or radius<=0: raise ValueError('Positive diffusivity, exchange and radius required')
    if times[0]!=0 or times[-1]>knots[-1] or knots[0]!=0: raise ValueError('Times must start at 0 and be covered by knots')
    if np.any(np.diff(knots)<=0) or np.any(np.diff(times)<=0): raise ValueError('Strictly increasing time axes required')
    if np.any(radii<0) or np.any(radii>radius+1e-15): raise ValueError('Radii outside domain')
    bi=beta*radius/a
    bounds=np.r_[0.,jn_zeros(0,modes)]
    mu=np.array([brentq(lambda x:x*j1(x)-bi*j0(x),bounds[i],bounds[i+1],xtol=1e-13) for i in range(modes)])
    A=2*j1(mu)/(mu*(j0(mu)**2+j1(mu)**2))
    lam=a*mu**2/radius**2
    basis=j0(np.outer(mu,radii/radius)); avg_basis=2*j1(mu)/mu
    b0=A*(initial-values[0]); bm=np.empty((len(times),modes)); bm[0]=b0
    integ_surface=np.zeros(len(times)); integral_past=0.
    for k in range(len(knots)-1):
        start,end=knots[k:k+2]
        if start>=times[-1]: break
        slope=(values[k+1]-values[k])/(end-start)
        ids=np.flatnonzero((times>start)&(times<=end))
        dt=times[ids]-start
        # E=(1-exp(-lambda*dt))/lambda, stable also for small lambda*dt.
        E=-np.expm1(-dt[:,None]*lam)/lam
        bm[ids]=b0*np.exp(-dt[:,None]*lam)-slope*A*E
        int_b=b0*E-slope*A*(dt[:,None]-E)/lam
        integ_surface[ids]=integral_past+int_b@j0(mu)
        dt_end=min(end,times[-1])-start
        E_end=-np.expm1(-dt_end*lam)/lam
        integral_past+=float((b0*E_end-slope*A*(dt_end-E_end)/lam)@j0(mu))
        b0=b0*np.exp(-dt_end*lam)-slope*A*E_end
    ambient=np.interp(times,knots,values)
    field=ambient[:,None]+bm@basis
    mean=ambient+bm@avg_basis
    # Initial data are prescribed exactly; an incompatible Robin initial trace
    # is represented by its series only for t>0, not used to alter the initial data.
    initial_projection_error=float(np.max(np.abs(field[0]-initial)))
    field[0]=initial; mean[0]=initial
    cumulative=-2*beta/radius*integ_surface
    surface=ambient+bm@j0(mu)
    grad_surface=bm@(-mu/radius*j1(mu))
    robin=-a*grad_surface-beta*(surface-ambient)
    balance=mean-initial-cumulative
    return dict(field=field,mean=mean,cumulative=cumulative,mu=mu,A=A,
                lambdas=lam,modes=modes,boundary_residual=float(np.max(abs(robin[1:]))),
                balance=float(np.max(abs(balance))),initial_projection_error=initial_projection_error)


def lumped_exact(rate, initial, knots, values, times):
    """Exact exponential segment solution of y'=rate*(ambient-y)."""
    times=np.asarray(times,dtype=float); out=np.empty(len(times));out[0]=initial
    y0=initial
    for k in range(len(knots)-1):
        a,b=knots[k:k+2]
        if a>=times[-1]: break
        ids=np.flatnonzero((times>a)&(times<=b));dt=times[ids]-a
        slope=(values[k+1]-values[k])/(b-a)
        E=-np.expm1(-rate*dt)/rate
        out[ids]=values[k]+slope*dt+(y0-values[k])*np.exp(-rate*dt)-slope*E
        d=min(b,times[-1])-a
        y0=values[k]+slope*d+(y0-values[k])*np.exp(-rate*d)-slope*(-np.expm1(-rate*d))/rate
    return out
