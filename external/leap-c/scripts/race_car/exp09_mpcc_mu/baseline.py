"""Run a fresh MPCC solver for every mu. No training in this entry point."""
from common import *
import argparse

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--solver', default='SQP', choices=['SQP','SQP_RTI'])
    p.add_argument('--n', type=int, default=10)
    p.add_argument('--horizon', type=float, default=2.)
    p.add_argument('--tol', type=float, default=.0001)
    p.add_argument('--rate-scale', type=float, default=10000.)
    p.add_argument('--exact', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--name', default='baseline_sweep')
    args=p.parse_args()
    out=OUTPUT/args.name; out.mkdir(exist_ok=False)
    kwargs=dict(solver=args.solver,n=args.n,horizon=args.horizon,tol=args.tol,rate_scale=args.rate_scale,exact=args.exact)
    assert abs(args.horizon/args.n-DT)<1e-12
    save_json(out/'config.json', dict(**kwargs,dt=DT,mu_bounds=[.08,.20],default_mu=.1,plant_substeps=10))
    results=[]
    for mu in ([.1] if args.probe else MU_VALUES):
        c=make_controller(**kwargs)
        result, trajectory=rollout(c,mu)
        results.append(result)
        save_csv(out/f'trajectory_mu{mu:.2f}.csv',trajectory)
        save_csv(out/'results.csv', results)
        save_json(out/'results.json', results)
        print(result, flush=True)
        del c
    log(args.name, f'配置 `{kwargs}`；环境 dt=0.2 s，RK4 内部10子步，同一控制保持0.2 s。每个 μ 新建 controller/solver。\n\n结果：`{args.name}/results.csv`\n\n'+str(results))

if __name__=='__main__': main()
