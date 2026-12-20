"""Fresh center-event Q3 run vs previously delivered full-maximum solution."""
import json,hashlib
from pathlib import Path
import numpy as np
from problem3 import solve,ROOT,P,serial
O=ROOT/'results/problem3_monotonicity';O.mkdir(exist_ok=True)

def main():
    if (O/'previous/solution.npz').exists():
        old=dict(np.load(O/'previous/solution.npz'))
        oldmeta=json.loads((O/'previous/solver.json').read_text(encoding='utf-8'))
    else:
        old=solve(n=3200,mesh_power=1.5,step_scale=.25,rtol=1e-10,diagnostics=True,event_mode='maximum')
        oldmeta=old.pop('meta')
    s=solve(n=3200,mesh_power=1.5,step_scale=.25,rtol=1e-10,diagnostics=True,event_mode='center')
    meta=s.pop('meta');np.savez_compressed(O/'center_solution.npz',**s)
    (O/'center_solver.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=serial),encoding='utf-8')
    assert np.array_equal(s['times'],old['times'])
    diffs={key:float(np.max(abs(s[key]-old[key]))) for key in ['data','mean','full_final','bisection','balance_records']}
    assert max(diffs.values())<1e-10
    assert abs(meta['root_seconds']-oldmeta['root_seconds'])<1e-8
    assert meta['min_surface_excess']>0 and meta['center_is_max']
    assert meta['max_outward_rise']<1e-10
    # A rewetting boundary must not silently use the center-only shortcut.
    bad_initial=np.column_stack((np.full(9,50.),np.full(9,.2))).ravel()
    rejected=False
    try:
        solve(n=8,plateau=[50.,.3],initial=bad_initial,start_time=15000.,stop_at=15001.,diagnostics=False,event_mode='center')
    except RuntimeError as e:
        if 'Center criterion conditions failed' not in str(e):raise
        rejected=True
    assert rejected
    general=solve(n=8,plateau=[50.,.3],initial=bad_initial,start_time=15000.,stop_at=15001.,diagnostics=False,event_mode='maximum')
    assert general['meta']['min_surface_excess']<0
    report=dict(status='PASS',center_root_hours=meta['root_hours'],old_root_hours=oldmeta['root_hours'],
        root_difference_seconds=meta['root_seconds']-oldmeta['root_seconds'],field_max_differences=diffs,
        min_surface_excess_at_accepted_nodes=meta['min_surface_excess'],max_outward_rise=meta['max_outward_rise'],
        center_is_max=meta['center_is_max'],audit_rows=len(s['monotonicity_records']),
        rewetting_guard_passed=rejected,maximum_mode_retained=True,
        scope='Conditional continuum proof supplemented by accepted-time numerical checks, not interval-arithmetic certification of the exact solution.',
        solver_sha256=hashlib.sha256((ROOT/'code/problem3.py').read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
