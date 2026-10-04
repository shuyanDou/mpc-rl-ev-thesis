# Running the race_car SAC-FOP 500k example on a cloud VM

This directory is a self-contained package to run the **full, original** leap-c
`scripts/race_car/run_sac_fop.py` experiment on a many-core cloud VM, because the
run is multi-**week** on the local laptop but multi-**day** on the cloud.

Everything here ships *inside* the source bundle, so once the bundle is on the VM
the whole recipe is `bootstrap.sh` then `launch.sh`.

---

## 1. What actually runs (verified original parameters)

`python scripts/race_car/run_sac_fop.py --seed 0 --with-val --reuse-code --num-threads <vCPUs>`

All hyperparameters are the upstream PR-#295 example values (verified 2026-07-24;
the exp01–06 tweaks are **not** in effect):

| | value |
|---|---|
| controller | `race_car` (global cost-weight interface, 14 learnable dims) |
| variant | `fop` (parameter noise, no entropy correction) |
| train_steps | **500 000** |
| train_start | 5 000 |
| val_freq | 25 000 (→ 20 validations + a checkpoint each) |
| batch_size | 256 |
| update_freq | 4 |
| γ / τ | 0.995 / 0.005 |
| lr (q/π/α) | 3e-4 |
| init_alpha | 0.05 |
| reward | `progress` |
| plant mismatch | Cm1×0.85, Cr0=Cr2×1.30 (a designed PR-#295 feature) |
| cost weights | Q[0]=1e-1, learnable box ±10% (upstream) |

`--num-threads` is the **only** thing added to the script — a pure performance knob
that parallelizes the batch OCP solve across cores. It does **not** change results
(each MPC in the batch is independent), so the experiment is byte-identical to the
default; it just runs N× faster. Default (unset) = leap-c's 4 threads.

---

## 2. Time & cost estimate

Basis: measured on the local i7-8750H (4 threads) — each `update_freq=4` step runs a
**batch-256 differentiable-MPC backward ≈ 18 s**; the other 3-of-4 steps are ~15 ms.
Blended ≈ **4.6 s/step → 500k ≈ 26 days locally**. The batch solve parallelizes ~1/threads,
so:

| vCPUs / threads | ~per-step | ~500k wall (naive) | realistic* |
|---|---|---|---|
| 4 (laptop) | 4.6 s | 26 days | — |
| 8 | 2.3 s | 13 days | ~9–13 d |
| **16** | 1.2 s | 6.7 days | **~4–6 d** |
| **32** | 0.6 s | 3.5 days | **~2–4 d** |
| 64 | 0.3 s | 1.8 days | ~1.5–2.5 d |

\*realistic = naive minus two effects that both help: (a) modern cloud CPUs (GCP c2d/c3)
are ~1.3–1.6× faster per core than the i7-8750H; (b) the `ACADOS_MINSTEP` solver-retry
storms that dominate the *early* untrained phase subside as the policy converges, so the
back half is cheaper. Scaling may go slightly sublinear past ~16–32 threads (memory
bandwidth on the batch solve), so 32 is roughly the sweet spot.

**Cost (GCP, within the $300 free credits):** a 32-vCPU `c2d-standard-32` at ~$1.2/hr
on-demand for ~3 days ≈ **~$85** (or ~1/3 that on Spot). 16-vCPU for ~5 days ≈ ~$70.

---

## 3. VM recommendation

- **Use a compute-optimized x86-64 VM with 16–32 vCPUs and ≥32 GB RAM.**
  GCP `c2d-standard-32` (128 GB) or `c3-standard-22`; AWS `c7i.8xlarge`; Azure `F32s_v2`.
- **RAM matters:** the replay `buffer_size=1_000_000` needs headroom (this is what makes
  the run risky on the 7.7 GB laptop). Any 16-vCPU compute VM has ≥32 GB, so it's fine.
- **OS image: Ubuntu 24.04 LTS** (ships Python 3.12; leap-c needs ≥3.11). On 22.04 the
  default python3 is 3.10 — `bootstrap.sh` fails fast and tells you how to add 3.11.
- **Disk:** 30 GB is plenty (outputs are small; acados build ~2 GB).
- **Avoid** the Oracle Always-Free Ampere A1 (only 4 OCPU, ARM): 4 cores ≈ laptop speed and
  ARM needs a different BLASFEO target. Not worth it for this CPU-bound batch workload.
- GPU is useless here — acados is CPU-bound and the NNs are tiny. Do **not** pay for one.

---

## 4. Procedure

### Step 1 — build the bundle (LOCAL machine)
```bash
bash /home/shuyan/thesis/external/leap-c/scripts/race_car/cloud/make_bundle.sh
# -> ~/leapc-bundle.tar.gz   (already built once at /home/shuyan/thesis/leapc-bundle.tar.gz)
```
This packages the leap-c working tree **including the uncommitted race_car code**
(a plain `git clone` on the VM would miss it). acados is not included — it's rebuilt on
the VM from the pinned commit.

### Step 2 — copy to the VM and bootstrap
```bash
scp ~/leapc-bundle.tar.gz USER@VM_IP:~/
ssh USER@VM_IP
# --- on the VM ---
mkdir -p ~/leapc && tar -xzf ~/leapc-bundle.tar.gz -C ~/leapc
bash ~/leapc/scripts/race_car/cloud/bootstrap.sh      # ~10–20 min (acados build + pip)
```
`bootstrap.sh` installs OS deps, clones+builds acados `v0.5.4` (commit `e0759960`) with
OpenMP, makes a venv with CPU torch + pinned deps, and editable-installs acados_template
and leap-c. It ends with an import sanity check.

### Step 3 — launch training (inside tmux)
```bash
tmux new -s train
bash ~/leapc/scripts/race_car/cloud/launch.sh          # auto-detects vCPUs for --num-threads
# detach: Ctrl-b then d      reattach: tmux attach -t train
```
Output goes to `~/leapc/output/race_car_sac_fop_500k_seed0/` (log: `run.log`).
The launcher auto-restarts on a crash and resumes from the last checkpoint.

---

## 5. Monitoring

```bash
tail -f ~/leapc/output/race_car_sac_fop_500k_seed0/run.log        # step progress
# TensorBoard (forward the port over ssh, or bind 0.0.0.0 + open firewall):
source ~/leapc-venv/bin/activate
tensorboard --logdir ~/leapc/output/race_car_sac_fop_500k_seed0
```
Watch for: `step`, the periodic `Validation at N:` blocks (score / lap length /
`terminated`), and — for SAC health — `q_loss`, `alpha`, `pi_loss` in `loss_log.csv`
(these are the divergence signals from the exp08 write-up; on cartpole they stayed healthy).

## 6. Fetch results back
```bash
# from LOCAL:
rsync -avz USER@VM_IP:~/leapc/output/race_car_sac_fop_500k_seed0/ \
      /home/shuyan/thesis/external/leap-c/output/race_car_sac_fop_500k_seed0/
```
You get: `ckpts/` (best model), `val_log.csv` (score curve), `loss_log.csv`,
`train_log.csv`, per-validation `val_log_step*.npz/json` (race_car channels), a lap
`.mp4`, tfevents, and `config.yaml` (the full resolved config — proof of params).

## 7. If it crashes / you need to resume
Just re-run `launch.sh` (or reattach tmux — the auto-restart loop handles it). Because the
output dir is fixed and `--reuse-code` skips the ~16 s OCP recompile, `init_run()` picks up
the last checkpoint (saved every 25k steps, so ≤~1 restart-hour is lost).

---

## Notes / caveats
- `--with-val` was smoke-tested locally: the step-0 validation and the `val_num_rollouts=3`
  aggregation run cleanly for this config (the ragged-stats crash noted in older logs was
  curriculum-env-specific, not present here).
- `ACADOS_MINSTEP` / "QP status 3" warnings in the log are **normal** — the solver retries
  and recovers; they're loudest early (untrained policy) and thin out as it learns.
- Expectation management: prior local experiments (exp01–06) found MPC+RL did **not** beat
  pure MPC on this task under shorter schedules; the point of the full 500k run is to see
  whether the upstream-length schedule changes that. Result interpretation is separate from
  getting the run to complete.
