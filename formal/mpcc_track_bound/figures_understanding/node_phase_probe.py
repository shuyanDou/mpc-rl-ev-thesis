"""Diagnostic (not a formal run): where do the control instants fall around corner D?
Final platform, val start 7000 (and 7005), mu 0.200-0.262 + a few sieve values; each lap's
pass/fail and max|n| checked against the formal record."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/shuyan/thesis")
from formal.common import mpcc as P            # noqa
import common as exp12                         # noqa
from formal.mpcc_track_bound import bound as B # noqa

GCE = Path("/home/shuyan/thesis/gce_results/thesis-vm/formal/mpcc_track_bound")
_orig = exp12.SubstepPlant.__call__
TRACE = []
def _logged(self, x, u, dt):
    y = _orig(self, x, u, dt); TRACE.append(np.array(self.substep_states)); return y
exp12.SubstepPlant.__call__ = _logged

ref = {}
for pat in ("const_shard*of*", "const_ext_shard*of*"):
    for d in GCE.glob(pat):
        if d.is_dir():
            for line in (d / "laps.jsonl").read_text().splitlines():
                r = json.loads(line); j = r["job"]
                if j["split"] == "val":
                    ref[(round(j["mu"], 3), j["seed"])] = r
B.configure_evaluation()
kw = json.loads((GCE / "prize_plan" / "plan.json").read_text())["controller_kwargs"]
kw["mu_bounds"] = tuple(kw["mu_bounds"])
ctrl = exp12.make_controller(**kw); fb = exp12.Fallback(kw, exp12.make_env().unwrapped.cfg)
mus = [round(x, 3) for x in np.arange(0.200, 0.2405, 0.005)] + [round(x, 3) for x in np.arange(0.241, 0.2605, 0.001)] \
      + [0.265, 0.27, 0.3, 0.305, 0.31, 0.315, 0.33, 0.35, 0.405]
out = []
for seed in (7000, 7005):
    for mu in mus:
        TRACE.clear()
        rec = B.drive(ctrl, fb, seed, mu=mu)
        f = ref[(mu, seed)]
        same = rec["lap_time_interp_s"] == f["lap_time_interp_s"] and rec["max_abs_n"] == f["max_abs_n"]
        a = np.stack(TRACE)
        cs = np.r_[a[:, 0, 0], a[-1, -1, 0]]; cn = np.r_[a[:, 0, 1], a[-1, -1, 1]]
        # control instants inside corner D [7.75, 8.15]
        inC = [(round(float(s), 3), round(float(n), 4)) for s, n in zip(cs, cn) if 7.70 <= s <= 8.20]
        # the step whose substeps reach the window max in [7.6, 8.4]
        sub_s = a[:, 1:, 0].ravel(); sub_n = np.abs(a[:, 1:, 1].ravel())
        w = (sub_s > 7.6) & (sub_s < 8.4)
        ipk = np.flatnonzero(w)[np.argmax(sub_n[w])]; k = ipk // 5
        out.append(dict(seed=seed, mu=mu, bitwise=same, track=rec["track_012"], max_n=rec["max_abs_n"],
                        lap=rec["lap_time_interp_s"], corner_nodes=inC,
                        peak_step=(round(float(a[k, 0, 0]), 3), round(float(a[k, -1, 0]), 3)),
                        peak_step_len=round(float(a[k, -1, 0] - a[k, 0, 0]), 3),
                        node_n_at_entry=round(float(abs(a[k, 0, 1])), 4),
                        window_peak=float(sub_n[ipk]), fail_s=rec["fail_s"]))
        o = out[-1]
        print(seed, mu, "same" if same else "DIFF", "IN " if o["track"] else "OUT", f"{o['max_n']:.4f} lap {o['lap']:.3f}",
              "peak step", o["peak_step"], o["peak_step_len"], "nodes in corner", inC, flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
