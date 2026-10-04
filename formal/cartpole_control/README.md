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
| Validation score at step 0 | 0.8373414278030396 in both, bitwise |
| Validation score at step 10 000 | pending (`python -m formal.cartpole_control.reconcile`) |

**Expected result.** The July run reached a validation score of about 19.5 (out of 20) from
step 90 000 on, with all 20 validation episodes succeeding at most validations. The formal
runs should show the same across seeds. Later evaluations (best constant reference,
shuffled and replayed references, critic direction) use the checkpoints saved at every
validation in `seed<N>/ckpts/`.
