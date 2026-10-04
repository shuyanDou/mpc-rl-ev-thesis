"""Read current logs without touching the training process."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import json
import statistics

OUT=Path(__file__).resolve().parents[3]/'output/exp09_mpcc_mu'
run=OUT/'smoke_10k'

def read(name):
    path=run/name
    if not path.exists(): return []
    with path.open() as f:
        rows=list(csv.DictReader(f))
    return [{k:float(v) for k,v in row.items()} for row in rows if all(v not in (None,'') for v in row.values())]

def main():
    grad=read('gradient_log.csv'); loss=read('loss_log.csv'); val=read('val_log.csv'); ep=read('train_episode_log.csv')
    latest=max([r['timestamp'] for rows in [grad,loss,val,ep] for r in rows],default=0)
    window=grad[-100:]
    data=dict(recorded_step=latest,complete=(run/'timing.json').exists(),updates=len(grad),episodes=len(ep),
        success_rate=statistics.mean(r['success'] for r in ep) if ep else None,
        violation_rate=statistics.mean(r['violation'] for r in ep) if ep else None,
        last_validation=val[-1] if val else None,last_loss=loss[-1] if loss else None,
        recent_entropy_Q_grad_ratio_median=statistics.median(r['actor_entropy_grad_norm']/max(r['actor_q_grad_norm'],1e-20) for r in window) if window else None,
        recent_physical_zero_fraction=statistics.mean(r['physical_dudp_zero_fraction'] for r in window) if window else None)
    stamp=datetime.now(ZoneInfo('Europe/Berlin')).isoformat()
    (OUT/'LIVE_STATUS.md').write_text(f'# 当前实验状态\n\n更新：{stamp}\n\n'+
        ('训练已结束。' if data['complete'] else f'训练进行中；已记录至少 {latest:.0f}/10000 步，日志可能滞后于正在计算的步骤。')+
        '\n\n```json\n'+json.dumps(data,indent=2,ensure_ascii=False)+'\n```\n')
    print(json.dumps({k:v for k,v in data.items() if k!='last_loss'},ensure_ascii=False))

if __name__=='__main__': main()
