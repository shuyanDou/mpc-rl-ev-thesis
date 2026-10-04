"""Analyze saved replay/checkpoints. No environment, controller, solver or training.

Loads only locally generated checkpoints; all network evaluations use saved weights.
"""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'output/exp09_mpcc_mu'
os.environ.setdefault('MPLCONFIGDIR', str(OUT/'mplconfig'))
import csv, json, math
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def savecsv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def read(path):
    with path.open() as f: return [{k:float(v) for k,v in r.items()} for r in csv.DictReader(f)]

def main():
    dest=OUT/'analysis';dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cp=OUT/'smoke_10k/ckpts'
    buf=torch.load(cp/'last_buffer.ckpt',weights_only=False)['_extra_state']['buffer']
    assert len(buf)==10000
    obs=np.array([b[0] for b in buf]); act=np.array([b[1] for b in buf]); nxt=np.array([b[3] for b in buf])
    reward=np.array([b[2] for b in buf]); te=np.array([b[4] for b in buf])
    mu=np.array([float(b[5].solver_input.p_global.reshape(-1)[0]) for b in buf])
    status=np.array([int(np.asarray(b[5].status).reshape(-1)[0]) for b in buf])
    pred=np.array([b[5].iterate.x.reshape(-1,7)[1,:6] for b in buf])
    track=np.loadtxt(ROOT/'leap_c/examples/race_car/assets/LMS_Track.txt')
    L=track[-1,0]
    violation=np.abs(nxt[:,1])>.17
    applied=np.clip(act,[-10,-2],[10,2])
    integral_unclipped=obs[:,4:6]+.2*applied
    clipping=np.abs(integral_unclipped)>[1.,.4]
    ends=np.r_[np.max(np.abs(obs[1:]-nxt[:-1]),axis=1)>1e-9,True]
    starts=np.r_[True,ends[:-1]]
    episode_ids=np.cumsum(starts)-1
    step_in_ep=np.arange(len(buf))-np.maximum.accumulate(np.where(starts,np.arange(len(buf)),0))
    timeout=(step_in_ep==99)&~te&~violation
    assert np.array_equal(te,nxt[:,0]>L)
    assert np.all(np.flatnonzero(violation|te|timeout) < len(buf))
    assert np.all(ends[violation|te|timeout])
    recomputed=120*(nxt[:,0]-obs[:,0])-186*.2+30*te-150*violation
    error=float(np.max(np.abs(reward-recomputed)))
    assert error<1e-7
    rows=[dict(timestamp=i,episode=int(episode_ids[i]),episode_step=int(step_in_ep[i]),mu=mu[i],
        reward=reward[i],done_buffer=int(te[i]),violation=int(violation[i]),timeout=int(timeout[i]),
        solver_status=int(status[i]),s=obs[i,0],n=obs[i,1],v=obs[i,3],u0=act[i,0],u1=act[i,1],
        throttle_clipped=int(clipping[i,0]),steering_clipped=int(clipping[i,1])) for i in range(len(buf))]
    savecsv(dest/'replay_diagnostics.csv',rows)

    # Direct evaluation of saved critic tensors; normalization matches SacCritic.
    qstate=torch.load(cp/'10000_q.ckpt',weights_only=True)
    ob=torch.tensor(obs,dtype=torch.float32)
    ac=torch.tensor(act,dtype=torch.float32,requires_grad=True)
    lo=torch.tensor([-2.5,-.25,-math.pi,-1.,-1.,-.4])
    hi=torch.tensor([9.,.25,math.pi,3.,1.,.4])
    z=torch.cat(((ob-lo)/(hi-lo),(ac-torch.tensor([-10.,-2.]))/torch.tensor([20.,4.])),dim=1)
    qs=[]; gs=[]
    for i in range(2):
        x=z
        for layer in [0,2,4,6]:
            x=F.linear(x,qstate[f'mlp.{i}.mlp.{layer}.weight'],qstate[f'mlp.{i}.mlp.{layer}.bias'])
            if layer!=6:x=F.relu(x)
        gs.append(torch.autograd.grad(x.sum(),ac,retain_graph=True)[0].numpy())
        qs.append(x.detach().numpy().reshape(-1))
    gc=np.sum(gs[0]*gs[1],axis=1)/(np.linalg.norm(gs[0],axis=1)*np.linalg.norm(gs[1],axis=1)+1e-20)
    qmean=(qs[0]+qs[1])/2
    # Diagnostic comparison to realized discounted behavior return (not soft-Q ground truth).
    returns=np.zeros(len(buf))
    for i in reversed(range(len(buf))): returns[i]=reward[i]+(.99*returns[i+1] if not ends[i] else 0.)
    savecsv(dest/'critic_replay_diagnostics.csv',[dict(timestamp=i,q1=qs[0][i],q2=qs[1][i],
        critic_action_gradient_cosine=gc[i],realized_behavior_discounted_return=returns[i]) for i in range(len(buf))])

    # Deterministic quadrature of each archived scalar Gaussian policy, no rollouts.
    nodes,weights=np.polynomial.hermite.hermgauss(100); weights/=np.sqrt(np.pi)
    policies=[]
    for step in range(1000,10001,1000):
        p=torch.load(cp/f'{step}_pi.ckpt',weights_only=True)
        raw,logstd=p['mlp.param'].tolist()
        loc=float(p['param_distribution.loc'][0]);scale=float(p['param_distribution.scale'][0]);pad=float(p['param_distribution.padding'])
        anchor=np.arctanh((.1-loc)/(scale*(1+2*pad)))
        mean=raw+anchor; sd=np.exp(np.clip(logstd,-4,2));zz=mean+sd*np.sqrt(2)*nodes
        samples=loc+scale*(1-2*pad)*np.tanh(zz)
        tc=2*(np.log(2)-zz-np.logaddexp(0,-2*zz))
        H=.5*np.log(2*np.pi*np.e)+logstd+np.sum(weights*tc)+np.log(scale)
        def cdf(m):
            inv=np.arctanh(np.clip((m-loc)/(scale*(1-2*pad)),-1+1e-12,1-1e-12))
            return .5*(1+math.erf((inv-mean)/(sd*np.sqrt(2))))
        policies.append(dict(timestamp=step,raw_mean=raw,log_std=logstd,unsquashed_std=sd,
            greedy_mu=loc+scale*(1-2*pad)*np.tanh(mean),stochastic_mu_mean=np.dot(weights,samples),
            stochastic_mu_std=np.sqrt(np.dot(weights,(samples-np.dot(weights,samples))**2)),
            probability_mu_above_point10=1-cdf(.1),probability_mu_near_point15=cdf(.155)-cdf(.145),
            entropy_normalized=2*H,alpha=float(torch.load(cp/f'{step}_log_alpha.ckpt',weights_only=True).exp())))
    savecsv(dest/'checkpoint_policy.csv',policies)

    gradients=read(OUT/'smoke_10k/gradient_log.csv')
    phases=[]
    for lower,upper in [(500,2000),(2000,5000),(5000,8000),(8000,10000)]:
        g=[r for r in gradients if lower<=r['timestamp']<upper]
        phases.append(dict(start=lower,end=upper,updates=len(g),
            entropy_Q_ratio_median=float(np.median([r['actor_entropy_grad_norm']/max(r['actor_q_grad_norm'],1e-20) for r in g])),
            entropy_larger_fraction=float(np.mean([r['actor_entropy_grad_norm']>r['actor_q_grad_norm'] for r in g])),
            opposing_fraction=float(np.mean([r['actor_grad_cosine']<0 for r in g])),
            task_mean_gradient=float(np.mean([r['actor_q_mean_grad'] for r in g])),
            entropy_mean_gradient=float(np.mean([r['actor_entropy_mean_grad'] for r in g]))))
    savecsv(dest/'gradient_phases.csv',phases)
    summary=dict(transitions=len(buf),reward_identity_max_error=error,completed_episodes=int(te.sum()),
        violation_episodes=int(violation.sum()),timeout_episodes=int(timeout.sum()),unfinished_tail_steps=int(step_in_ep[-1]+1),
        violation_with_bootstrap=int(np.sum(violation&~te)),solver_status_counts=dict(Counter(map(int,status))),
        solver_failure_fraction=float(np.mean(status!=0)),negative_speed_fraction=float(np.mean(nxt[:,3]<=0)),
        nominal_boundary_exceeded_fraction=float(np.mean(np.abs(nxt[:,1])>.12)),
        raw_action_out_of_bounds_fraction=float(np.mean(np.any(act!=applied,axis=1))),
        throttle_clipped_fraction=float(clipping[:,0].mean()),steering_clipped_fraction=float(clipping[:,1].mean()),
        nominal_prediction_rmse=np.sqrt(np.mean((pred-nxt)**2,axis=0)).tolist(),
        nominal_prediction_rmse_solver_success=np.sqrt(np.mean((pred[status==0]-nxt[status==0])**2,axis=0)).tolist(),
        nominal_prediction_abs_error_median=np.median(np.abs(pred-nxt),axis=0).tolist(),
        violations_after_status0=int(np.sum(violation&(status==0))),
        observation_out_of_declared_bounds_fraction=float(np.mean(np.any((obs<lo.numpy())|(obs>hi.numpy()),axis=1))),
        heading_out_of_declared_bounds_fraction=float(np.mean(np.abs(obs[:,2])>math.pi)),
        reward=dict(mean=float(reward.mean()),std=float(reward.std()),min=float(reward.min()),max=float(reward.max())),
        mu=dict(mean=float(mu.mean()),std=float(mu.std()),min=float(mu.min()),max=float(mu.max()),
                mean_absolute_step_change=float(np.mean(np.abs(np.diff(mu))[~starts[1:]]))),
        critics=dict(value_disagreement_median=float(np.median(np.abs(qs[0]-qs[1]))),
            value_disagreement_mean=float(np.mean(np.abs(qs[0]-qs[1]))),action_gradient_cosine_median=float(np.median(gc)),
            opposed_action_gradient_fraction=float(np.mean(gc<0)),q_mean=float(qmean.mean()),
            realized_behavior_return_mean=float(returns.mean()),NOTE='Replay is training data; behavior returns differ from current soft-policy Q and are not calibration ground truth.'),
        gradient_phases=phases,final_policy=policies[-1])
    (dest/'offline_summary.json').write_text(json.dumps(summary,indent=2))
    # Check archived checkpoints; intermediate iterates were not logged.
    summary['checkpoint_log_std_within_clamp']=all(-4<p['log_std']<2 for p in policies)
    (dest/'offline_summary.json').write_text(json.dumps(summary,indent=2))

    plt.rcParams.update({'font.size':10,'axes.grid':True})
    fig,ax=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    colors=np.where(violation,'tab:red',np.where(status!=0,'tab:orange','tab:blue'))
    ax[0,0].scatter(np.arange(len(buf)),mu,c=colors,s=1,alpha=.35);ax[0,0].set(xlabel='Environment step',ylabel='Actual sampled mu')
    e=read(OUT/'smoke_10k/train_episode_log.csv')
    for ok,label,c in [(True,'Completed','tab:blue'),(False,'Failure / timeout','tab:red')]:
        es=[r for r in e if bool(r['success'])==ok]
        ax[0,1].scatter([r['timestamp'] for r in es],[r['lap_time'] for r in es],s=12,c=c,label=label)
    ax[0,1].set(xlabel='Environment step',ylabel='Episode duration incl. approach [s]');ax[0,1].legend()
    bins=np.linspace(-2,L,23);centers=(bins[:-1]+bins[1:])/2
    counts,_=np.histogram(obs[:,0],bins);fails,_=np.histogram(obs[status!=0,0],bins)
    ax[1,0].bar(centers,fails/np.maximum(counts,1),width=.4);ax[1,0].set(xlabel='Track coordinate s [m]',ylabel='Rollout solver failure fraction')
    ax[1,1].scatter(nxt[:,0],nxt[:,1],s=1,c=colors,alpha=.3)
    for edge in [.12,-.12]:ax[1,1].axhline(edge,c='k',ls='--')
    for edge in [.17,-.17]:ax[1,1].axhline(edge,c='r',ls=':')
    ax[1,1].set(xlabel='Track coordinate s [m]',ylabel='Lateral offset n [m]',title='Dashed: track bound; dotted: violation threshold')
    fig.savefig(dest/'replay_health.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(12,4),constrained_layout=True)
    for label,c,subset in [('Completed','tab:blue',[r for r in e if r['success']]),
                           ('Violation','tab:red',[r for r in e if r['violation']]),
                           ('Timeout','tab:orange',[r for r in e if not r['success'] and not r['violation']])]:
        ax[0].scatter([r['timestamp'] for r in subset],[r['lap_return'] for r in subset],s=12,c=c,label=label)
        ax[1].scatter([r['lap_time'] for r in subset],[r['lap_return'] for r in subset],s=12,c=c,label=label)
    with (OUT/'baseline_sweep/results.csv').open() as f:
        base=list(csv.DictReader(f))
    for m,ls in [(.08,'--'),(.10,':')]:
        score=next(float(r['score']) for r in base if abs(float(r['mu'])-m)<1e-8)
        for panel in ax:panel.axhline(score,c='k',ls=ls,label=f'Fixed mu={m:.2f} completed')
    ax[0].set(xlabel='Environment step',ylabel='Undiscounted episode return',title='All 204 finished training episodes')
    ax[1].set(xlabel='Episode duration incl. approach [s]',ylabel='Undiscounted episode return',ylim=(-1100,-150),title='Zoom: returns > -1100 (timeouts outside view)')
    for r in e:
        if r['violation'] and r['lap_return']>-375:
            ax[1].annotate(f"{r['lap_time']:.1f}s: {r['lap_return']:.1f}",(r['lap_time'],r['lap_return']),xytext=(5,5),textcoords='offset points',fontsize=8,color='tab:red')
    ax[0].legend(fontsize=7,loc='lower left')
    fig.savefig(dest/'reward_ranking.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
    steps=[p['timestamp'] for p in policies]
    for key in ['greedy_mu','stochastic_mu_mean']:ax[0].plot(steps,[p[key] for p in policies],label=key)
    ax[0].axhline(.08,c='k',ls=':',label='best fixed (env criterion)');ax[0].legend();ax[0].set(xlabel='Steps',ylabel='mu')
    ax[1].plot(steps,[p['stochastic_mu_std'] for p in policies]);ax[1].set(xlabel='Steps',ylabel='Std of physical mu')
    ax[2].plot(steps,[p['probability_mu_above_point10'] for p in policies]);ax[2].set(xlabel='Steps',ylabel='P(mu > 0.10)')
    fig.savefig(dest/'policy_distribution.png',dpi=170);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    audit=read(OUT/'audit/finite_difference.csv')
    for eps in [.001,.0001]:
        a=[r for r in audit if r['eps']==eps]
        ax[0].semilogy([r['s'] for r in a],[r['relative_error'] for r in a],'.-',label=f'eps={eps}')
        ax[1].plot([r['s'] for r in a],[r['cosine'] for r in a],'.-',label=f'eps={eps}')
    ax[0].set(xlabel='State s [m]',ylabel='Relative derivative error');ax[1].set(xlabel='State s [m]',ylabel='Derivative direction cosine')
    for a in ax:a.legend()
    fig.savefig(dest/'finite_difference_audit.png',dpi=170);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
