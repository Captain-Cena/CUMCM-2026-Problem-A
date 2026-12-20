"""重新计算 Q4 的验证证据，不使用任何数值缓存。
"""
import argparse
from problem4 import run,save,FORMAL_CONFIG

def main():
    ap=argparse.ArgumentParser(description='Default: both provisional official uniform-shrinkage solutions. Extra studies are opt-in.')
    ap.add_argument('--suite',choices=['formal','convergence','scenarios'],default='formal');a=ap.parse_args()
    rows=[]
    def case(name,**kw):
        s=run(name,**kw); rows.append(dict(name=name,**s['meta']));save(a.suite+'.json',rows)
    if a.suite=='formal':
        for latent in [False,True]:
            case('latent_solution' if latent else 'solution',**dict(FORMAL_CONFIG,latent=latent))
    elif a.suite=='convergence':
        for latent in [False,True]:
            prefix='latent' if latent else 'main'
            for n in [200,400,800,1600]:case(f'{prefix}_n{n}',n=n,latent=latent)
            for scale in [.5,.25]:case(f'{prefix}_time{scale}',n=800,latent=latent,step_scale=scale)
            case('latent_solution' if latent else 'solution',**dict(FORMAL_CONFIG,latent=latent))
    else:
        case('eulerian',n=800,geometry='eulerian')
        case('fixed',n=800,geometry='fixed')
        case('latent_empirical_density',n=800,latent=True,latent_basis='empirical')
        case('environment_setpoint',n=800,plateau=[50,.05])
        from problem4 import Solver
        case('environment_last',n=800,plateau=Solver(n=10).env[-1,1:])

if __name__=='__main__':main()
