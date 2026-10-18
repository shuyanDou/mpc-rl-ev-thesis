"""Re-drive formal laps on the laptop and keep every plant substep (|n| between control instants).

Formal lap records keep only the per-step maximum of |n|; this replays the exact controller of
the formal run (same kwargs, same start seed, same fallback) and checks that lap time, max |n|
and step-end max |n| equal the VM record bit for bit before saving the trajectory.
"""
import json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/shuyan/thesis")
from formal.common import mpcc as P            # noqa: E402  (puts scripts/exp12 on sys.path)
import common as exp12                         # noqa: E402
from formal.mpcc_track_bound import bound as B # noqa: E402

GCE = Path("/home/shuyan/thesis/gce_results/thesis-vm/formal/mpcc_track_bound")
OUT = Path(sys.argv[1])

# (label, stage glob, config/controller source, mu, split, seed)
LAPS = [
    ("final_in",  "const_shard*of*",            "final",       0.242, "val",  7000),
    ("final_out", "const_shard*of*",            "final",       0.243, "val",  7000),
    ("b012_in",   "tune2_z100_smooth_shard*",   "z100_smooth", 0.185, "tune", 5000),
    ("b012_out",  "tune2_z100_smooth_shard*",   "z100_smooth", 0.190, "tune", 5000),
]

_orig = exp12.SubstepPlant.__call__
TRACE = []


def _logged(self, x, u, dt):
    y = _orig(self, x, u, dt)
    TRACE.append(np.array(self.substep_states))   # 6 states: step start + 5 substeps
    return y


exp12.SubstepPlant.__call__ = _logged


def formal_record(stage, mu, split, seed):
    for d in sorted(GCE.glob(stage)):
        if not d.is_dir():
            continue
        for line in (d / "laps.jsonl").read_text().splitlines():
            r = json.loads(line)
            j = r["job"]
            if j.get("split") == split and j["seed"] == seed and abs(j["mu"] - mu) < 1e-12 \
                    and j.get("kind", "const") == "const":
                return r
    raise KeyError((stage, mu, split, seed))


def main():
    B.configure_evaluation()
    final_kw = json.loads((GCE / "prize_plan" / "plan.json").read_text())["controller_kwargs"]
    final_kw["mu_bounds"] = tuple(final_kw["mu_bounds"])
    built = {}
    out = {}
    for label, stage, src, mu, split, seed in LAPS:
        kw = final_kw if src == "final" else B.controller_kwargs(src)
        key = json.dumps(kw, sort_keys=True, default=str)
        if key not in built:
            ctrl = exp12.make_controller(**kw)
            fb = exp12.Fallback(kw, exp12.make_env().unwrapped.cfg)
            built[key] = (ctrl, fb)
        ctrl, fb = built[key]
        TRACE.clear()
        rec = B.drive(ctrl, fb, seed, mu=mu)
        ref = formal_record(stage, mu, split, seed)
        same = {k: rec[k] == ref[k] for k in ("lap_time_interp_s", "max_abs_n", "max_abs_n_step_end",
                                               "steps", "solver_failures", "track_012")}
        print(label, mu, seed, same, rec["lap_time_interp_s"], ref["lap_time_interp_s"], flush=True)
        sub = np.stack(TRACE)                         # steps x 6 x 6
        out[label] = dict(mu=mu, split=split, seed=seed, config=src, bitwise=same,
                          lap_time=rec["lap_time_interp_s"], max_abs_n=rec["max_abs_n"],
                          max_abs_n_step_end=rec["max_abs_n_step_end"], exit_s=rec["exit_s"],
                          n_bound=kw.get("n_bound", 0.12),
                          substeps=sub[:, :, :2].tolist())   # (s, n) only
    OUT.write_text(json.dumps(out))


main()
