"""No-training checks: default reproducibility, integrator refinement, du/dmu FD."""
from common import *
from copy import deepcopy

def main():
    out=OUTPUT/'audit'; out.mkdir(exist_ok=False)
    cfg=json.loads((OUTPUT/'baseline_sweep/config.json').read_text())
    kwargs={k:cfg[k] for k in ['solver','n','horizon','tol','rate_scale','exact']}
    results=[]
    for substeps in [10,20]:
        result, traj=rollout(make_controller(**kwargs),.1,substeps=substeps)
        result['plant_substeps']=substeps; results.append(result)
        save_csv(out/f'default_substeps{substeps}.csv',traj)
    save_json(out/'reproducibility.json',results)
    env=make_env(); obs,_=env.reset(seed=0); controller=make_controller(**kwargs)
    ctx=None; snapshots=[]
    for step in range(40):
        if step%5==0:
            snapshots.append((step,obs.copy(),deepcopy(ctx)))
        with torch.no_grad():
            ctx,u=controller(torch.tensor(obs,dtype=torch.float32)[None], torch.tensor([[.1]]),ctx=ctx)
        obs,_,te,tr,_=env.step(u.numpy()[0])
        if te or tr: break
    env.close()
    rows=[]
    # A dedicated solver object for each finite-difference mu; explicit identical
    # contexts below restore the primal/dual iterate for every comparison.
    fd_controllers = {(eps, sign): make_controller(**kwargs)
                      for eps in [1e-3, 1e-4] for sign in [-1, 1]}
    c=make_controller(**kwargs)
    for step,obs,prior in snapshots:
        obs_t=torch.tensor(obs,dtype=torch.float32)[None]
        ctx,u=c(obs_t,torch.tensor([[.1]],requires_grad=True),ctx=deepcopy(prior))
        jac=c.jacobian_action_param(ctx)[0,:,0]
        for eps in [1e-3,1e-4]:
            actions=[]; statuses=[]
            for sign in [-1,1]:
                c_fd=fd_controllers[eps,sign]
                with torch.no_grad():
                    ct,act=c_fd(obs_t,torch.tensor([[.1+sign*eps]]),ctx=deepcopy(prior))
                actions.append(act.numpy()[0]); statuses.append(int(np.asarray(ct.status).reshape(-1)[0]))
            fd=(actions[1]-actions[0])/(2*eps)
            rows.append(dict(step=step,s=obs[0],eps=eps,status=int(np.asarray(ctx.status).reshape(-1)[0]),
                status_minus=statuses[0],status_plus=statuses[1],du0_dmu=jac[0],du1_dmu=jac[1],
                dvtheta_dmu=jac[2],fd_u0=fd[0],fd_u1=fd[1],
                relative_error=float(np.linalg.norm(jac[:2]-fd)/(np.linalg.norm(fd)+1e-8)),
                cosine=float(np.dot(jac[:2],fd)/(np.linalg.norm(jac[:2])*np.linalg.norm(fd)+1e-20))))
            save_csv(out/'finite_difference.csv',rows)
    log('只读评估与灵敏度核查', '未进行额外训练。独立默认 μ 重复及积分加密：`audit/reproducibility.json`；相同观测/相同 warm-start、独立 solver 中心差分：`audit/finite_difference.csv`。')

if __name__=='__main__': main()
