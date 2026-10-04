"""One 10k SAC-FOP smoke; no large-run option. Run baseline.py first."""
from common import *
from instrumented_trainer import InstrumentedTrainer
from run_sac_fop import create_cfg
from dataclasses import asdict
import time

class SmokeTrainer(InstrumentedTrainer):
    def validate(self):
        # A new solver at every checkpoint also isolates evaluation from training batches.
        train_controller = self.pi.controller
        self.pi.controller = make_controller(**self.controller_kwargs)
        try:
            result, trajectory = rollout(self.pi.controller, policy=self.pi)
        finally:
            self.pi.controller = train_controller
        result['timestamp'] = self.state.step
        save_json(self.output_path/f'validation_{self.state.step}.json', result)
        save_csv(self.output_path/f'validation_{self.state.step}.csv', trajectory)
        self.report_stats('val', dict(score=result['score'], length=result['steps'],
            terminated=float(result['completion']), violation=float(result['violation']),
            mu=result['mu'], elapsed_s=result['elapsed_s'],
            lap_time_interp_s=result['lap_time_interp_s'] or float('nan'),
            solver_failures=result['solver_failures']), with_smoothing=False)
        print('[validation]', result, flush=True)
        return result['score']

def main():
    baseline=OUTPUT/'baseline_sweep'
    bcfg=json.loads((baseline/'config.json').read_text())
    bresults=json.loads((baseline/'results.json').read_text())
    default=next(r for r in bresults if abs(r['mu']-.1)<1e-12)
    assert default['completion'] and not default['violation'] and default['solver_failures']==0
    assert len(bresults)==13, 'Complete pure-MPCC sweep before training'
    kwargs={k:bcfg[k] for k in ['solver','n','horizon','tol','rate_scale','exact']}
    out=OUTPUT/'smoke_10k'; out.mkdir(exist_ok=False)
    cfg=create_cfg('race_car_mpcc_v2_mu', 0, variant='fop', ckpt_modus='all').trainer
    cfg.train_steps=10_000; cfg.train_start=500; cfg.val_freq=1000
    cfg.val_num_rollouts=1; cfg.val_num_render_rollouts=0; cfg.val_report_score='final'
    cfg.batch_size=64; cfg.buffer_size=20_000; cfg.update_freq=8
    cfg.gamma=.99; cfg.tau=.02; cfg.lr_pi=.003
    cfg.log.interval=100; cfg.log.window=200; cfg.log.verbose=False
    cfg.actor.mlp.hidden_dims=None; cfg.actor.residual=True
    cfg.actor.distribution_kwargs={}
    cfg.critic_extractor_name='scaling'
    # Keep upstream temperature heuristic to test the hypothesized contradiction.
    cfg.target_entropy=None
    torch.set_num_threads(1)
    trainer=SmokeTrainer(cfg=cfg,val_env=make_env(),train_env=make_env(),
        controller=make_controller(**kwargs),output_path=out,device='cpu',dtype=torch.float32)
    trainer.controller_kwargs=kwargs
    # The padded transform otherwise shifts 0.100000 to 0.100008.
    with torch.no_grad():
        d=trainer.pi.param_distribution
        anchor=torch.tensor([.1])
        desired=torch.atanh((anchor-d.loc)/(d.scale*(1-2*d.padding)))
        trainer.pi.mlp.param[0]=desired[0]-d.inverse(anchor)[0]
    save_json(out/'run_config.json',dict(trainer=asdict(cfg),controller=bcfg,reward=asdict(REWARD),
        resolved_target_entropy=trainer.target_entropy,entropy_norm=trainer.entropy_norm,
        notes='Observation-independent scalar Gaussian actor; standard per-step sampling, no lap latch; fresh solver per validation.'))
    log('启动唯一一次 10k SAC-FOP smoke',
        '纯 MPCC 全部13点扫描已完成。配置见 `smoke_10k/run_config.json`。\n\n'
        '保留历史 v10 的标量 residual actor、batch64/update8/gamma.99/tau.02/lr_pi.003；使用标准逐步参数探索，消除整圈锁存与更新分布不一致。'
        '保留默认目标熵作诊断；新记录每次更新的梯度分解及正确的零梯度比例。验证每次新建 solver。')
    start=time.monotonic()
    score=trainer.run()
    save_json(out/'timing.json',dict(wall_time_s=time.monotonic()-start,train_steps=trainer.state.step,final_score=score))
    log('10k SAC-FOP smoke 完成', f'训练步数 {trainer.state.step}；最终 score={score}；耗时 {time.monotonic()-start:.1f} s。最终结果见 `smoke_10k/validation_10000.json`。')

if __name__=='__main__': main()
