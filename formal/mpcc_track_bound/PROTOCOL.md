# Protocol: the MPCC track bound enforced by the MPC, and the prize left for a position-dependent μ

Written 2026-10-11, before any formal lap of this folder was driven. Phases 0-2 of the plan
agreed in the conversation of 2026-10-10/11 ("执行清单"); Shuyan's instruction of 2026-10-11:
carry out phases 0, 1 and 2 on `thesis-vm`, report, and do not start phase 3 (training).
Decisions marked "Claude" were taken under that instruction and are open for Shuyan to revise.

## Purpose

1. Phase 1: choose an MPCC platform on which the 0.12 m track bound is enforced by the MPC
   itself, so that no lap leaves the track for a reason the learner would have to discover.
2. Phase 2: on that platform, measure whether a position-dependent μ (the straight/corner
   hand schedule) can still beat the best constant μ. This decides between training (3A) and a
   multi-condition task (3B). Phase 2 also reports how much the platform change alone gains,
   and replicates the earlier learned checkpoints on fresh starts.

## Evidence that motivates the change (laptop diagnostics, 2026-10-11, not formal runs)

- The |n| <= 0.12 m bound is a soft constraint with linear slack weight 0.1 and quadratic
  weight 0.001 (`mpcc_learnable_acados_ocp_v2.py`, `COST_SCALE * 100` and `COST_SCALE`), against
  a contouring weight of 10.
- The platform's solver profile `smooth` keeps HPIPM's barrier at `tau_min = 1e-3`. With the
  small slack weight every slack settles near tau / (dt z - lambda), measured 0.15-0.17 m at
  every shooting node, so the bound acts near 0.27 m.
- All 1480 sweep laps of `mpcc_margin_schedule` that exceed 0.12 m do so already at a control
  step end (median 0.157 m), i.e. the MPC plan leaves the track. Every boundary lap checked
  leaves at the last corner (s 7.6-8.2 m); the plan commits near s = 5.3 m.
- At the commitment step of const 0.1265, start 8009, the plan that leaves the track has a
  higher cost without any slack penalty (-0.3052) than a plan that stays inside (-0.3196): the
  exit is a worse local optimum of the SQP, not a profitable trade.
- Raising the slack weight of n alone to 10 or 100 (run-time `cost_set`, same platform
  otherwise): 0 exits in 50 laps at μ 0.1265-0.15 on starts 8000-8004; μ 0.15 laps 6.842 s
  (5/5 at z = 100). Those five starts belong to the old test set and are therefore not used as
  test starts here.

## Platform (unchanged parts)

As `formal/common/mpcc.py` and `formal/mpcc_margin_schedule/PROTOCOL.md`: learnable Frenet
MPCC v2, only μ learnable, N = 20, T = 2 s, full SQP with exact Hessian, HPIPM, shifted warm
start, nominal plant (the MPC's own model), control step 0.1 s in 5 substeps, at most 200
steps, fallback (re-solve at μ 0.10, then the last plan, then brake), start s = -2 m at rest
with n ~ U[-0.02, 0.02] m and alpha ~ U[-0.05, 0.05] rad drawn from the start seed, lap time
from s = 0 to s = 8.7105 m. Lateral acceleration: soft limit 4 m/s^2 in the MPC, recorded,
not part of any rule (`alat_mode = report`; the plant has no tyre saturation).

## What a configuration changes

| Setting | Values in phase 1 | Code |
|---|---|---|
| Linear slack weight of the \|n\| bound only, `n_slack_l1` | 0.1 (current), 10, 30, 100, 1000 | new argument of `export_learnable_mpcc_v2_frenet_ocp`, passed by `exp12.ExperimentPlanner`; library name suffix `_nz<value>`; `None` (= 0.1) keeps every earlier controller unchanged |
| Solver profile | `smooth` (tol 1e-6, tau_min 1e-3, current) and `tight` (tol 1e-6, tau_min 0) | `exp12.SOLVER_PROFILES` (unchanged) |
| SQP iteration limit | 200 (current); 400 only in step 1b | runtime option |

The quadratic slack weights and the other four soft constraints (a_long, a_lat, D, delta)
are not changed. The MPC's bound stays at 0.12 m (no tightening).

## Starts

| Set | Seeds | Use |
|---|---|---|
| Tune | 5000-5019 (20) | phase 1 only |
| Validation | 7000-7019 (20) | selection in phase 2 (selection only, as before) |
| Test | **8100-8159 (60)** | reports only, each policy driven once |

Disjoint from the development seeds (0, 101, 102, 3000-3029, 4000-4029, 6000-6059), the earlier
test starts 8000-8059, the vehicle starts 9000-9009 and the pair-data seeds 10000-13199.

## Rules

| Rule | Definition | Role |
|---|---|---|
| `pass_012` | lap completed; \|n\| <= 0.12 m at every substep; no solver failure; no fallback; no timeout; never v < 0 | primary in the first phase-1 round; reported throughout |
| `track_012` | lap completed; \|n\| <= 0.12 m at every substep; no timeout; never v < 0 (solver failures allowed: the fallback takes over that step) | **primary from the second phase-1 round on (Shuyan 2026-10-12)** |

Every lap also records whether it left 0.12 m (`exit_012`, with the arc length of the first
exit) and whether any solve failed (`solver_fail`, with the acados status and arc length).
Selection rule everywhere: more admissible laps first, then the lower mean admissible lap
time; ties go to the smaller μ (or the smaller pair).

## Phase 0 (Claude, 2026-10-11)

- New branch `formal-mpcc-track-bound` from `formal-mpcc-margin-schedule` (`50359b9`); that
  branch is not merged to master (open for Shuyan).
- New experiment folder; `formal/mpcc_margin_schedule/` and its results are left unchanged.
- Open, not answered in this session: the outcome of the 2026-10-05 supervisor meeting; whether
  the platform change and SAC-ZOP are acceptable to the supervisors (needed before phase 3).

## Phase 1: platform choice (`tune.py`)

- Reconcile first: the current configuration reproduces two earlier formal laps bitwise (const
  0.1265 and hand (0.135, 0.115) on start 8000) and the build-time z = 100 reproduces the
  run-time diagnostic lap (const 0.15, start 8000).
- Grid: 10 configurations = {0.1, 10, 30, 100, 1000} x {smooth, tight}, iteration limit 200;
  constants μ = 0.100, 0.105, ..., 0.300 (41); tune starts 5000-5019. 8200 laps.
- Per configuration, over μ in [0.12, 0.20] (17 values, 340 laps):
  1. no lap leaves 0.12 m;
  2. laps with a solver failure at most 5 %.
  A configuration meeting both is feasible.
- Choice among the feasible: the best constant of each configuration (selection rule over all
  41 μ, `pass_012`, tune starts); the configuration with the most admissible laps of its best
  constant, then the fastest best constant; configurations within 10 ms of the fastest are
  tied, and the tie goes to the lowest mean wall time per lap over the range, then the smaller
  z, then `smooth`, then the smaller iteration limit.
  Why lap time before compute time (a change from the checklist, which named compute time
  first): the platform is the MPC that every later comparison uses as its baseline; choosing
  the fastest feasible one makes that baseline the strongest available, which is the
  conservative choice for any later claim.
- Step 1b, only if no configuration is feasible: the two configurations without exits that
  have the fewest solver-failure laps are driven again with iteration limit 400 (same grid),
  and the rule is applied to all configurations. If no configuration is free of exits, phase 2
  is not started and Shuyan decides.
- Output: `tune_summary/{summary.json, table.csv, selection.json}`; `selection.json` holds the
  chosen configuration, its controller settings and its best tune constant μ*.

## Phase 1, second round: the MPC-side bound (`tune2.py`, Shuyan 2026-10-12)

Result of the first round (LEDGER §6.3): no configuration was feasible. With slack weight >= 30
and tau_min 1e-3 no lap left 0.12 m at a control-step end; every remaining exit happened between
two 0.1 s shooting nodes (substep |n| 0.13-0.167 m, at s 7.8 and 2.0-2.1), at mu 0.190 and mu >=
0.205. A laptop diagnostic with the MPC's bound lowered at run time (0.10/0.09/0.08, tune starts
5000-5004) kept all 105 laps inside 0.12 m.

Shuyan's decisions after the first round: the primary rule judges the path only (`track_012`);
solver failures are reported, not counted; the MPC's own |n| bound is tightened below the track
half-width; then phase 2 as planned.

- New code argument `n_bound` (MPC-side bound of |e_c| = |n|; `None` = 0.12) in
  `export_learnable_mpcc_v2_frenet_ocp`, passed by `exp12.ExperimentPlanner`, library suffix
  `_nb<value>`. It must be set when the OCP is built: the feasible initializer and the warm-start
  shifter (`mpcc_initializer_v2.py`, `mpcc_warmstart_v2.py`) read the built bound (a run-time
  `constraints_set` changes the solver but not them; 0.3 ms lap difference in the reconcile).
- Configurations: slack weight 100, tau_min 1e-3 (`smooth`), SQP limit 200, MPC bound 0.12
  (control, the first round's `z100_smooth`), 0.11, 0.10, 0.09.
- Constants 0.100-0.350 in steps of 0.005 (51), tune starts 5000-5019: 4080 laps.
- Reconcile: the control reproduces a first-round lap bitwise; with bound 0.10 no control step
  ends beyond 0.10 m. `select` also counts how many control laps repeat the first round bitwise.
- Feasible: no lap fails `track_012` for mu in [0.12, 0.30] (37 constants x 20 starts = 740 laps per
  configuration). Choice among the feasible: most `track_012` laps of the best constant, then
  the fastest best constant (`track_012`, all 51 mu); within 10 ms: the lowest mean wall time per
  lap over the range, then the larger bound. No feasible configuration: stop, Shuyan decides.
- Every lap now also records the fallback level used at each failed solve.
- Output `tune2_summary/{summary.json, table.csv, selection.json}`.

### Second-round result and the revised platform rule (Shuyan 2026-10-12, before any phase-2 lap)

No configuration met the gate: every MPC bound has a clean mu ceiling (every mu from 0.100 up to
it 20/20 inside 0.12 m: bound 0.12 to 0.185, 0.11 to 0.205, 0.10 to 0.250, 0.09 to 0.270); above
it the laps leave the track between two nodes at the corner-D entry (s 7.8), with the pass count
flipping between 0 and 20 from one mu to the next. Shuyan decided to run phase 2 on bound 0.10
(Claude's recommendation). The rule that picks it, written after the second-round results and
applied by `tune2 --stage select_clean`: per configuration the best constant inside its
contiguous clean range from mu 0.100; the fastest such constant; within 10 ms the lower wall time,
then the larger bound. Result: `z100_smooth_b0p10`, mu* = 0.25 (5.951 s, 20/20). Output
`tune2_revised/selection.json`; the gate's `tune2_summary/selection.json` is kept as it was.

## Phase 2: the prize on the chosen platform (`prize.py`)

`plan` reads only `tune2_revised/selection.json` (the second phase-1 round, revised rule) and fixes:

- Constants: 0.100-0.300 in steps of 0.005 (up to 0.350 if μ* >= 0.24), plus μ* +- 0.010 in
  steps of 0.001; every constant on the 20 validation and the 60 test starts.
- Hand schedules: the development schedule rule unchanged (`margin.hand_schedule_policy`:
  mu = mu_s + (mu_c - mu_s) c_t from the curvature preview, rate limit 0.01 per step), on a
  7 x 7 grid mu_s, mu_c in c + {-0.06, -0.04, -0.02, 0, 0.02, 0.04, 0.06}, c = μ* rounded to
  0.005; validation starts only. If the selected pair lies on the grid edge, one ring is added
  (offsets +-0.08, validation starts) and the selection is repeated once over all pairs.
  (Written as +-0.03 in steps of 0.01 when μ* was expected near 0.15; scaled on 2026-10-12, before
  any phase-2 lap, to the same +-24 % of μ* = 0.25. The rate limit is unchanged.)
- The selected pair is driven once on the test starts.
- Fixed references on the test starts (reported, never selected):

  | Name | What |
  |---|---|
  | `old_const` | current platform, μ 0.1265 (the earlier validation-selected baseline) |
  | `old_hand` | current platform, hand schedule (0.135, 0.115) |
  | `old_alpha0` | current platform, `mpcc_nominal_training/state_alpha0_seed1` step 45 000 |
  | `old_e6` | current platform, `mpcc_margin_schedule/e6_seed1` step 55 000 |
  | `new_alpha0`, `new_e6` | the same two actors (their own box and anchor) on the chosen platform |

Statistics as in `mpcc_margin_schedule` (`evaluate.paired`): pass counts with Wilson
intervals, exact McNemar test, lap-time difference paired over the starts admissible for
both, bootstrap 95 % interval (10 000 resamples, seed 20261006).

Decision (on the test starts, under the primary rule `track_012` from 2026-10-12, selected
schedule against the validation-selected constant; selections on validation also use
`track_012`; `pass_012` is reported next to every number):

- prize: admissible laps >= those of the constant minus 1, the lower bound of the 95 %
  interval of the paired difference > 0, and the mean paired gain >= 20 ms;
- prize: next phase 3A (training on this platform); no prize: next phase 3B (multi-condition
  task). Phase 3 is not started under this protocol.

Also reported: the chosen platform's validation-selected constant against `old_const` (gain
of the platform change), against `old_hand`, `old_alpha0`, `old_e6`; the old references
against `old_const` (replication on fresh starts); the best constant in hindsight on the test
starts (report only).

## Phase 2b: schedules and constants around 0.35 (`prize2.py`, Shuyan 2026-10-12, after the phase-2 results)

Phase 2 found no prize, but its schedule grid (centred on the tune-start optimum 0.25, at most
0.33 after the ring) never reached the validation-selected constant 0.35, which is the top of its
own constant grid. Added on Shuyan's request, after seeing the phase-2 results, and reported as
such:

- Constants 0.355-0.450 in steps of 0.005 (20) on the validation and test starts.
- Schedules (same rule as phase 2): mu_s in {0.35, 0.36, 0.37, 0.38, 0.39, 0.40, 0.42, 0.45} x
  mu_c in {0.31, 0.33, 0.35, 0.37} (32 pairs; includes "straight above 0.35, corner at 0.35"), on
  the validation starts.
- Selection over every candidate of phases 2 and 2b (constants and schedules separately, rule
  `track_012`, validation starts); the selected schedule is driven on the test starts if it has
  no test laps yet. Decision rule as in phase 2. Check: schedule (0.35, 0.35) and constant 0.35
  must drive identical laps.

## Phase 3: RL from a poor initial mu (`pairs3.py`, `train3.py`; Shuyan 2026-10-12)

Question: on the chosen platform, does MPCC+RL improve the lap time stably from a poor initial
value? Shuyan's decisions: mu box [0.08, 0.40] (open, the regular region and the sieve), SAC-ZOP
added next to SAC-FOP, both actor kinds, 3 seeds per arm (changed from 5 before any run), the
exit penalty unchanged (-600).

- Platform: phase 1's selection (MPC bound 0.10, slack weight 100, tau_min 1e-3).
- Initial deterministic mu 0.10 in every state (7.3 s laps; the output layer is zeroed and its
  bias holds the anchor, as in every earlier run).
- Training semantics: a sub-step beyond 0.12 m ends the episode with -600; a fallback takes over
  a failed solve without ending the episode or costing reward (rule `track_012`); timeout -600.
  Reward otherwise as before (+120 per metre, -186 per second, +30 on completion).
- Arms (3 seeds each, 0, 1, 2):

  | Arm | Critic | Actor |
  |---|---|---|
  | `fop_state` | Q(s, u), actor gradient through the MPC, pair supervision (weight 10) | MLP 3 x 256, inputs n, alpha, v, curvature preview |
  | `fop_global` | as above | one mu per lap (two scalars, latched per training episode) |
  | `zop_state` | Q(s, mu), no MPC derivative (leap-c SAC-ZOP, following the official `scripts/run_sac_zop.py`) | as `fop_state` |
  | `zop_global` | as above | as `fop_global` |

- Shared: gamma 0.995, tau 0.02, batch 64, buffer 40 000, an update every 4 steps from step 200,
  actor and alpha from step 700 on every 2nd critic update (after 75 critic updates), lr_q 3e-4,
  lr_pi 1e-4 (state; the value of every earlier state actor; 3e-4 moved mu from 0.10 to 0.31 within
  62 actor updates in the laptop smoke test) or 1e-3 (global; two scalars), lr_alpha 3e-4,
  automatic alpha from 0.05 with target entropy -2, two critics 3 x 256 on the full 11
  observations (scaling extractor) for both algorithms, 50 000 steps, validation at step 0 and
  every 5 000 steps on the 20 validation starts under both rules.
- SAC-ZOP additions to the official trainer (listed in `train3.py`): the fallback, a value-terminal
  flag for violations and timeouts, the per-lap latch, the delayed actor start, the formal
  validation, the scaling critic extractor.
- Pair data for the SAC-FOP critic (`pairs3.py`): a base lap at a constant mu ~ U[0.08, 0.40]; at
  one state mu is moved by +-h for one step (h 0.005 or 0.01), then the constant 0.20 drives to the
  lap end; phase-3 training semantics; 800 training (seeds 14000-14999) and 150 hold-out
  (15000-15199) valid pairs. Gate: balanced sign accuracy of an offline critic >= 0.65 on the
  hold-out pairs; the SAC-FOP arms run whatever the gate value (Shuyan asked for both
  algorithms) and the value is reported.
- Success, per arm (fixed now): at least 2 of the 3 seeds have (a) the LAST checkpoint (50 000)
  with 20/20 `track_012` validation laps and a mean lap at least 0.6 s faster than its step-0
  validation, and (b) 20/20 at every checkpoint from 30 000 to 50 000.
- Test (after training, each policy once on the 60 test starts): every run's last checkpoint and
  its validation-selected checkpoint (`track_012`, more passes then faster), against the
  constants 0.10 (initial), 0.225 (end of the regular region) and 0.35 (phase 2), and the schedule
  (0.38, 0.35) (phase 2b); paired statistics as in phase 2.
- Machine (Shuyan's rule: a second VM only if every run can start at once): thesis-vm alone, in two
  waves. A SAC-FOP run keeps about 4 cores busy (its batch solves; 4 batch-solver threads), a
  SAC-ZOP run about one. Wave 1: `fop_state` x 3, `zop_state` x 3, `zop_global` seed 0; wave 2
  (started automatically when wave 1's SAC-FOP runs end): `fop_global` x 3, `zop_global` seeds
  1, 2. Thread counts change no result (batch solves are bitwise identical across thread counts).

## Phase 3z: SAC-ZOP with the entropy in z (`train3.py --entropy-coord z`; Shuyan 2026-10-13)

Written after phase 3 and before any phase-3z step. Reason (found by Shuyan, checked in the code
and the checkpoints): the SAC-FOP trainer (exp12 `instrumented_trainer.py`, lines 390-395) measures
the policy entropy in the pre-squash coordinate z in [-1, 1], log p_z = log p_mu + ln(half-width);
its normalised maximum is 2 ln 2 = 1.386, so the target -2 is reachable, and alpha fell from 0.05
to 0.010-0.013 in all six SAC-FOP runs. `ZopTrainer3` followed leap-c's `SacZopTrainer`, which
uses log p_mu itself; for the box [0.08, 0.40] the normalised maximum is 2 ln 0.32 = -2.279 < -2,
the alpha loss can never change sign, and alpha rose monotonically from 0.05 to 0.40-0.50 in all
six SAC-ZOP runs (`*_log_alpha.ckpt`). The two algorithms therefore did not share the entropy
regularisation the protocol meant them to share, and the physical coordinate also adds
-alpha ln(0.16)/0.5 = 3.67 alpha per step to the cost inside the critic's soft target.

- Change: SAC-ZOP's alpha loss, actor loss and soft target use log p_z = log p_mu + ln 0.16, as
  SAC-FOP does. Everything else is phase 3 unchanged: platform, box [0.08, 0.40], initial mu 0.10,
  target entropy -2, initial alpha 0.05, learning rates, update schedule, both actors, seeds 0, 1,
  2, 50 000 steps, validation every 5 000 steps, the success rule, and the test evaluation (last
  and validation-selected checkpoint on the 60 test starts, `eval3 --set p3z`, same references).
- Runs: `p3z_zop_{state,global}_seed{0,1,2}`; the loss statistics (alpha, entropy) are written
  to `loss_log.csv` for these runs (the phase-3 SAC-ZOP runs logged them only in checkpoints).
- The phase-3 SAC-ZOP runs (`p3_zop_*`) stay on disk and in the ledger unchanged; they are
  superseded by phase 3z and not used in the thesis (Shuyan 2026-10-13). The SAC-FOP runs are not
  rerun (they already use z).
- Machine: thesis-vm, the six runs at once (one core each), then the test evaluation in 16
  shards; the VM is stopped afterwards.

## Phase 3np: SAC-FOP without the pair loss (`train3.py --pair-weight 0`; Shuyan 2026-10-18)

Written after phases 3 and 3z and before any phase-3np step. Question: all six phase-3 SAC-FOP
runs trained with the pair loss (weight 10), and 115 of the 150 hold-out pairs say a higher mu
gives the higher return (`pairs3_gate/gate.json`), so the pair loss itself may have pushed mu up
into the sieve. What does SAC-FOP do on the chosen platform without it?

- Change: pair weight 0. The training pairs are still loaded but never sampled (exp12's trainer
  samples them only for a positive weight), so the critic loss is the TD loss alone; the
  hold-out pairs are still scored at every validation, as a measurement of the critic's mu
  direction only. 100 000 steps instead of 50 000 (Shuyan); validation and checkpoints every
  5 000 steps (21 validations). Seed 0 only, both actors (Shuyan: one seed each, look first).
- Everything else is phase-3 SAC-FOP unchanged: the platform of `tune2_revised` (MPC bound 0.10,
  slack weight 100, tau_min 1e-3, q_c 10, q_l 1), box [0.08, 0.40], initial mu 0.10, automatic
  alpha from 0.05 with target -2 in z, learning rates, update schedule, the training rule
  (`track_012` semantics, -600 on an exit), the phase-3 training and validation starts (n and
  alpha jitter as in phases 1-3; not the n-only starts of `mpcc_mu_qc_map`), 4 batch-solver
  threads. Runs: `p3_fop_nopair_{state,global}_seed0`.
- Checks: step-0 validation identical to the phase-3 SAC-FOP step 0 (constant 0.10, 20/20,
  7.314 s); no pair-loss value in `loss_log.csv`; actor updates from step 700.
- Read-outs (per checkpoint): `track_012` passes of 20, mean lap, lap-mean mu, exits; training
  exits; alpha; hold-out balanced sign accuracy. Compared with `p3_fop_{state,global}_seed0`
  (with the pair loss) and `p3z_zop_{state,global}_seed0` over their 50 000 steps, and on their own
  to 100 000. The phase-3 success conditions are reported per run on two horizons: as in
  phase 3 ((a) the 50 000 checkpoint 20/20 and >= 0.6 s faster than step 0, (b) 20/20 at every
  checkpoint 30 000-50 000) and stretched to 100 000 ((a) at 100 000, (b) 60 000-100 000).
- Predictions (written now). P1, from the two earlier no-pair SAC-FOP sets
  (`mpcc_nominal_training` `state_fixed_alpha_no_pair`, `mpcc_margin_schedule` E5b: mu fell to
  the bottom of its box, hold-out sign accuracy mostly below 0.5): mu falls below 0.10 towards
  0.08, laps get slower than step 0, sign accuracy stays below 0.5. P2: mu still climbs into the
  sieve (above 0.225) as with the pair loss. P3: mu climbs and settles below 0.225 with 20/20.
  Reading: P1, plain SAC-FOP does not improve and its critic points the wrong way; P2, the climb
  in phase 3 is SAC-FOP's own and not caused by the pair loss; P3, the pair loss caused the
  phase-3 instability.
- Test laps are not part of this step (Shuyan looks at the training results first).
- Machine: thesis-vm, both runs at once, each pinned with `taskset -c 8-15` so that the two use
  at most 8 of the 16 cores (Shuyan: the other 8 are for other experiments). Expected wall time
  about 14 h each (phase-3 SAC-FOP took 0.51 s per step), longer while other jobs share the cores.

## Compute and machines

All formal laps on `thesis-vm` (t2d-standard-16), one thread per job; the laptop for smoke
tests and reconcile only. Phase 1: 20 jobs (10 configurations x 2 shards). Phase 2: constants
10 shards, schedule grid 4 shards, 6 reference jobs, then the ring (if needed) and the test
laps of the selected pair.

## Changes

| Date | Change | By |
|---|---|---|
| 2026-10-11 | Protocol written before any formal lap | Claude, under Shuyan's instruction |
| 2026-10-11 | First phase-1 round: no feasible configuration; phase 2 not started (rule above) | protocol |
| 2026-10-12 | Primary rule `track_012` (path only; solver failures reported, not counted), decided after the first-round results | Shuyan |
| 2026-10-12 | Second phase-1 round: MPC-side bound 0.12/0.11/0.10/0.09 at slack weight 100, tau_min 1e-3; mu up to 0.35; criterion range [0.12, 0.30]; new argument `n_bound` (build time) | Shuyan (design proposed by Claude) |
| 2026-10-12 | Phase 2 reads `tune2_summary` (superseded below); fallback level recorded per lap | Claude |
| 2026-10-12 | Second round: no configuration met the gate; phase 2 runs on bound 0.10 under the revised platform rule above (`tune2_revised`), decided after the second-round results | Shuyan (Claude's recommendation) |
| 2026-10-12 | Schedule grid scaled to +-0.06 in steps of 0.02 (ring +-0.08), before any phase-2 lap | Claude |
| 2026-10-12 | Phase 2b added after the phase-2 results (grid did not reach the selected constant 0.35) | Shuyan |
| 2026-10-12 | Phase 3 written before any phase-3 lap: box [0.08, 0.40], SAC-FOP and SAC-ZOP, two actors, 3 seeds (Shuyan), exit penalty unchanged; state-actor lr 1e-4 after the smoke test | Shuyan / Claude |
| 2026-10-13 | Phase 3z: SAC-ZOP rerun with the entropy in z (its target -2 was unreachable in mu); phase-3 SAC-ZOP runs superseded, kept on disk | Shuyan (check and code by Claude) |
| 2026-10-18 | Phase 3np written before any phase-3np step: SAC-FOP with pair weight 0, both actors, seed 0, 100 000 steps, 8 cores | Shuyan (code by Claude) |
