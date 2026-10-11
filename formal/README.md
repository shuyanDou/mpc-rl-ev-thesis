# Formal experiments

Every number, table and figure in the thesis results chapter comes from this folder. The
earlier experiments (`experiments/`, `external/leap-c/scripts/race_car/exp01`–`exp11`,
`external/leap-c/scripts/exp12`) are the development history: they stay where they are,
unchanged, and are not rerun.

## Experiments

`LEDGER.md` lists every formal run with its full configuration, code version, machine, status
and the place of its results, in Chinese and English; it is the source of the thesis appendix.

| Folder | What it shows | Needs training | Thesis section | Status |
|---|---|---|---|---|
| `cartpole_control/` | Positive control: SAC-FOP learns a state-dependent MPC reference on cartpole, 5 seeds | yes | tbd | ported, reconciled (bitwise to step 10 000) |
| `mpc_sensitivity/` | Finite-difference check of the MPC's du/dμ against the analytic sensitivity | no | tbd | planned |
| `nmpc_q0_sweeps/` | Tracking NMPC: fixed Q[0] over the box (validation / test starts), straight/corner schedule oracle, per-vehicle constant | no | Results §6.2.1 | finished 2026-10-04 (SQP limit 50); results in `results/nmpc_q0_sweeps/` |
| `fixed_mu_sweep/` | Lap time and pass rate over the full fixed-μ range, and the best constant μ per car | no | tbd | planned |
| `hand_schedule/` | Hand-made "high μ on straights, low μ in corners" reference | no | tbd | planned |
| `critic_direction/` | Does the critic point μ in the direction that real rollouts say is better | yes | tbd | planned |
| `mpcc_nominal_training/` | SAC-FOP on the MPCC progress weight, nominal car: main method (state actor, fixed alpha, pair loss) and four one-change variants (no pair loss, alpha 0, automatic alpha, one mu per lap), seeds 0 and 1 | yes | tbd | written, reconciled (36/36 development sweep laps bitwise identical), running on GCE |
| `leapc_race_car_original/` | leap-c PR #295's race-car example unchanged (14 learnable cost weights, mismatched car, 500 000 steps): does the original example learn anything | yes | reference only | written 2026-10-05 |
| `mpcc_margin_schedule/` | MPCC under a 0.12 m lateral margin: fixed-μ sweep, hand schedules, straight/corner schedule backbone + network residual (with and without pair loss, residual-off control), network actor, test decision against the best constant | yes | tbd | protocol written 2026-10-06, no code |
| `mpcc_track_bound/` | MPCC with the 0.12 m track bound enforced by the MPC (slack weight of \|n\|, barrier floor): platform choice on tune starts, then the prize of a position-dependent μ over the best constant on fresh test starts, and the earlier learned checkpoints replayed | no | tbd | protocol written 2026-10-11 |
| `sac_fop_attribution/` | SAC-FOP on the race car and the controls that tell state adaptation from a better constant | yes | tbd | planned |
| `robustness/` | Train / validation / test cars, unseen-car pass rate and lap-time loss | yes | tbd | planned |

The folders are named after their content, not numbered, so the order of the results
chapter can change without moving any output. The "Thesis section" column links the two.

## Rules

1. **One folder per experiment.** Shared code goes to `common/`. Library code (models, MPC,
   trainers) stays in `external/leap-c` and is imported, never copied.
2. **Reconcile before the full run.** When code is ported from an old experiment, a short
   run of an old setting must reproduce the old numbers first. The check and its result live
   in the experiment folder (e.g. `cartpole_control/reconcile.py`).
3. **Run from committed code.** Every run writes `manifest.json` (commit, command, config,
   package versions, machine, wall time, headline results). A run refuses to start when
   `formal/`, `external/leap-c/` or `src/` has uncommitted changes; `ALLOW_DIRTY=1` overrides
   this for smoke tests only, and the uncommitted diff is then saved as `code_diff.patch`.
4. **Never overwrite or resume.** A run whose output directory exists is refused. A crashed
   run is started again from scratch under the same name after its directory is moved away.
5. **Same platform within one comparison.** All runs that are compared with each other in the
   thesis run on the same machine type (the GCE VM), with one OpenMP thread per job.
6. **Record every run in `LEDGER.md`.** A formal run is added when it starts (configuration,
   commit, machine) and completed when it ends (status, wall time, result location, headline
   results). Stopped, failed and comparison runs are listed too; entries are never deleted.

## Running

```bash
source activate.sh
# smoke test, uncommitted code allowed, output to a scratch folder
ALLOW_DIRTY=1 python -m formal.cartpole_control.train --seed 0 --steps 2000 --out /tmp/cp_smoke
# formal runs: detached, memory-capped jobs (same command on the laptop and on the VM)
bash formal/cartpole_control/launch_seeds.sh 0 1 2 3 4
systemctl --user list-units 'exp-formal-*'
```

On GCE: `gce/README.md` covers creating the VM and `gce/push_code.sh`. On the VM the code has
no `.git`, so `manifest.json` records the stamp `gce/push_code.sh` wrote
(`~/thesis/gce_code_version.txt`) instead of a commit. Pull results with
`bash gce/pull_results.sh --formal cartpole_control`; they land in
`gce_results/<VM>/formal/` and never overwrite anything in `output/`.

## Outputs

- `output/formal/<experiment>/<run>/`: everything a run writes (gitignored, can be GBs).
- `results/<experiment>/`: the small files the thesis cites (manifests, summary CSVs,
  figures), copied there by hand once a result is final, and committed.
