# Cartpole positive control

**Question.** When a state-dependent MPC parameter really helps, do the training pipeline and
the evaluation methods of this thesis find it? Cartpole is the case where it does help:
leap-c's own benchmark learns the MPC's pole-angle reference (`xref1`, one global learnable
parameter) as a function of the state, and the swing-up succeeds. If the same pipeline shows
no state-dependent gain on the race car, the pipeline is therefore not the reason.

**Setup.** SAC-FOP, variant `fop` (parameter noise, no entropy correction), 200 000 steps,
validation every 10 000 steps on 20 episodes, seeds 0–4, settings identical to leap-c's
`scripts/run_sac_fop.py --env cartpole --with-val` (see `train.py` for the two deliberate
differences, which only concern checkpoint files).

**Run.**

```bash
bash formal/cartpole_control/launch_seeds.sh 0 1 2 3 4    # about 2.5 h per seed on the laptop
```

**Reconciliation with the 2026-07-23 laptop run** (`output/cartpole_fop_200k_seed0`, seed 0):

| Check | Result |
|---|---|
| Config, 52 fields vs `run_sac_fop.py` | identical (ckpt_modus excepted on purpose) |
| Validation scores at steps 0 and 10 000, OpenMP threads unset (as in July) | 0.8373414278030396 and 9.41877555847168 in both, bitwise |
| Same, one OpenMP thread (the formal setting) | 0.8373443 and 9.6518383: step 0 differs by 3e-6, step 10 000 by 0.23 |

Both reconcile runs used commit `3057174` (outputs `output/formal/cartpole_control/
reconcile_july_seed0_ompdefault/` and `reconcile_july_seed0/`). So the formal script and the
leap-c edits made since July leave cartpole unchanged. The thread count alone changes the
floating-point rounding, and training turns a 3e-6 difference into a different learning
curve within 10 000 steps. Hence the rule that all compared runs use the same machine type
and one thread per job, and the July run is a reference for the level reached (about 19.5),
not for exact numbers. 10 000 steps took 810 s with one thread and 802 s unset, so more
threads do not speed up a single cartpole run on the laptop.

**Expected result.** The July run reached a validation score of about 19.5 (out of 20) from
step 90 000 on, with all 20 validation episodes succeeding at most validations. The formal
runs should show the same across seeds. Later evaluations (best constant reference,
shuffled and replayed references, critic direction) use the checkpoints saved at every
validation in `seed<N>/ckpts/`.
