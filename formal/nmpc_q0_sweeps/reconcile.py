"""Check that the formal NMPC platform (formal/common/nmpc.py) is the controller and plant of
the development runs, before the formal sweeps.

1. Numbers: fixed-Q[0] laps from the un-jittered start are compared with the development
   schedule sweep's fixed laps (external/leap-c/output/exp07_curvature_actor/
   exp07_e1_schedule_sweep_stage2.csv: same controller, plant, reward, start) and with the
   step-0 validation lap of the lap-constant SAC-FOP smoke run (a deterministic rollout at the
   untrained greedy Q[0] = 0.02001298: 346 steps, score 32.3853). That run's first TRAINING
   lap is not a reference: it was collected by the training loop, not by a fixed-Q[0] rollout,
   and scored 28.84 against 31.06 here for the same (rounded) Q[0] and the same 346 steps.
   Those runs counted lap time as steps x dt; the formal lap time interpolates the finish
   line, so steps and score are compared, not the lap time.
2. Solver resources: the same lap with the sweep's controller (1 batch-solver thread, 1
   pre-allocated solver) and with leap-c's defaults (4 threads, 256 solvers, as in the
   development runs) must give a bitwise identical trajectory.
Both checks use leap-c's 200 SQP iterations, the setting of the development runs. Then
3. the same laps are run with the platform's NLP_MAX_ITER and reported next to the 200-iteration
   laps, so the effect of the lower limit on these laps is on record (not a pass/fail check).

    ALLOW_DIRTY=1 python -m formal.nmpc_q0_sweeps.reconcile
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from formal.common import manifest, nmpc
from formal.common.paths import LEAPC_ROOT, run_dir
from formal.nmpc_q0_sweeps.sweep import EXPERIMENT

E1_CSV = LEAPC_ROOT / "output" / "exp07_curvature_actor" / "exp07_e1_schedule_sweep_stage2.csv"
# output/exp08_lap_constant_q0/run5k_.../stage2/val_log.csv, step 0 (2026-08-03)
EXP08_SMOKE = dict(q0=0.02001298, steps=346, score=32.38532818298865)


def lap(controller, q0: float) -> tuple[dict, str]:
    env = nmpc.make_env(nmpc.NOMINAL, jitter=False)
    states = []
    step = env.step

    def recording_step(action):  # keep every state so two laps can be compared bitwise
        out = step(action)
        states.append(out[0].copy())
        return out

    env.step = recording_step
    rec = nmpc.rollout(controller, env, nmpc.ConstantQ0(q0), nmpc.NOMINAL_START)
    return rec, hashlib.sha256(np.asarray(states).tobytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    out = a.out or run_dir(EXPERIMENT, "reconcile")
    if out.exists():
        raise SystemExit(f"{out} already exists")
    record = manifest.start(out, EXPERIMENT, dict(e1_csv=str(E1_CSV), exp08_smoke=EXP08_SMOKE))

    import torch

    torch.set_num_threads(1)
    old = {round(float(r["q_straight"]), 4): r for r in csv.DictReader(E1_CSV.open())
           if r["kind"] == "fixed" and float(r["q_straight"]) <= 0.17}
    ctrl1 = nmpc.make_controller(1, nlp_solver_max_iter=200)
    rows, ok = [], True
    for q0, ref in [*((q, old[q]) for q in sorted(old)), (EXP08_SMOKE["q0"], None)]:
        rec, digest = lap(ctrl1, q0)
        if ref is not None:
            old_steps, old_score = int(float(ref["steps"])), float(ref["score"])
            source = "schedule sweep (E1)"
        else:
            old_steps, old_score, source = EXP08_SMOKE["steps"], EXP08_SMOKE["score"], "lap-constant smoke, step-0 validation"
        same = rec["steps"] == old_steps and abs(rec["score"] - old_score) < 0.05 + 1e-9
        ok &= same
        rows.append(dict(q0=q0, source=source, steps=rec["steps"], old_steps=old_steps,
                         score=round(rec["score"], 4), old_score=old_score,
                         completed=rec["completed"], violation=rec["violation"],
                         lap_time=rec["lap_time"], digest=digest, match=same))
        print(rows[-1], flush=True)

    ctrl_default = nmpc.make_controller(None, None, nlp_solver_max_iter=200)
    _, d_default = lap(ctrl_default, 0.16)
    d1 = next(r["digest"] for r in rows if r["q0"] == 0.16)
    threads_identical = d1 == d_default
    print(f"sweep controller vs leap-c defaults at Q[0]=0.16: "
          f"{'bitwise identical' if threads_identical else 'DIFFERENT'}")
    ctrl_platform = nmpc.make_controller()
    low = []
    for r in rows:
        rec, digest = lap(ctrl_platform, r["q0"])
        low.append(dict(q0=r["q0"], steps=rec["steps"], score=round(rec["score"], 4),
                        lap_time=rec["lap_time"], completed=rec["completed"],
                        violation=rec["violation"], n_status_nonzero=rec["n_status_nonzero"],
                        steps_200=r["steps"], score_200=r["score"], lap_time_200=r["lap_time"],
                        identical_to_200=digest == r["digest"]))
        print(f"max_iter {nmpc.NLP_MAX_ITER}:", low[-1], flush=True)
    (out / "reconcile.json").write_text(json.dumps(
        dict(laps=rows, threads_identical=threads_identical,
             platform_max_iter=nmpc.NLP_MAX_ITER, laps_platform_max_iter=low),
        indent=2, default=float) + "\n")
    manifest.finish(out, record, "finished", all_match=bool(ok), threads_identical=threads_identical)
    print("all laps match the development runs" if ok else "MISMATCH, see reconcile.json")


if __name__ == "__main__":
    main()
