# Thesis rescue plan — reframe, finish, graduate by 2026-10-31

> Written 2026-08-23. **A proposal for you to read and decide on — it changes nothing.**
> `PROGRESS.md`, the registered proposal, the code and the paper are all untouched.
> 本文只是一份建议方案供你判断，**不改动任何东西**：`PROGRESS.md` 的路线图、已注册的
> proposal、代码、论文，全部原样保留。

---

## 1. Context — what is actually wrong (and what isn't)

**你不是卡住了，你是把一个已经完成的研究误读成了失败。**

Facts from the repo, not from feeling:

| Asset | State |
|---|---|
| leap-c `scripts/race_car/` | exp01–exp08, ~250 KB of experiment code, all runnable |
| Completed training runs | ~24 curriculum runs + 200k cartpole + 130k race_car + exp08 smoke/20k |
| Completed sweeps | exp04 Q[0] landscape; exp07 E1 (90 schedules), E1b (25 pts), E2 (K-hold), E3 (20 plants × 11 Q0 = 220 laps) |
| `src/ev_tv/` | full-size EV Frenet model + LMS track scaled to passenger dimensions + MPC + SAC-FOP planner, with tests |
| `thesis-paper/notes/` | 4 975 lines of LaTeX: part2 technical (1 180), part3 mechanisms (1 106), part4 experiment log (939), part5 literature (417) |
| `include/Theory.tex` | 842 lines of real content |
| Figures | ~20 self-made |

**The real defects are three, and all are fixable:**

1. **Nothing has been moved from `notes/part2..part5` into the actual chapters.**
   `Introduction.tex` (30 lines), `Methods.tex` (8), `Results.tex` (8), `Conclusion.tex` (8),
   `Abstract.tex` — all still Chalmers-template **lorem ipsum**. `Theory.tex` has **zero
   `\cite{}`** despite 16 bib entries, 6 `\todo{}`, three template sections left at L828–841,
   and three empty stub subsections at L691–693.

2. **Every experiment was run at (near-)zero plant/MPC mismatch.**
   `race_car/env.py` integrates RK4 on *the same continuous dynamics the OCP uses*. So "RL
   does not beat tuned MPC" is **the control condition, not the finding.** The proposition
   under test — that MPC+RL compensates model error — was never actually put on the stand.

3. **The thesis has been organised around whether a training run succeeds.**
   Six runs, six *different* mechanical failures (critic-horizon starvation; reward flatness
   on a fixed-distance track; a −262 crash cliff inside the parameter box; lr-bounded actor
   travel; `ckpt_modus="best"` saving nothing; best-of-N-vs-deterministic selection artifact).
   Any thesis whose result depends on run #7 finally working is a thesis with no floor.

**The reframe:** measure **how much there is to win** before asking whether RL wins it. That
number is computable by brute-force oracle search over MPC rollouts — cheap, deterministic,
CPU-only, no training. It is an **upper bound on every learning method**, so it stands
whether or not any RL run converges. Every existing negative result then becomes supporting
evidence: they sat where the prize was below the measurement noise floor.

`exp07_e3_plant_sweep.py` already computes exactly this quantity for one fixed mismatch
spread (ceiling = 0.05 s/lap). **The whole plan is: turn that one number into a curve.**

---

## 2. Recommended decisions — my calls, **none of them executed**

You asked me not to consult anyone and to choose; these are the choices. Nothing here has
been acted on. Overrule any row and the rest re-plans around it.
你让我自己拍板，这就是拍板结果——但**一件都还没做**，随便推翻哪条我重排。

| # | Decision | Rationale |
|---|---|---|
| D1 | **Central claim = adaptation-ceiling study**, not a three-way method comparison | Main results come from MPC sweeps, not training runs. Has a floor. |
| D2 | **Platform: leap-c `race_car` primary + `src/ev_tv` full-size EV as a scale check** | Zero porting cost for all existing results; the EV check answers "where is the electric vehicle" with ~1 week of work, reusing `SplineTrack` (same LMS geometry, scaled) and `FrenetKinematicParams.from_default_vehicle()`. |
| D3 | **At most 2 new RL runs**, both launched by Sep 10, frozen Sep 20 regardless of state | Conclusions must not depend on them. Either outcome is reportable. |
| D4 | **Drop from scope:** torque vectoring, over-actuation, CarMaker, Strategy B (safety filter), pure-RL baseline | Supervisor already cut TV/4-wheel on 2026-06-05. Rest is unreachable in 10 weeks. Each gets a paragraph in Outlook. |
| D5 | **Retitle** (see §3) | Current title promises torque vectoring on an over-actuated EV; none was done. A title that does not match the work is the single most damaging thing at defence. |
| D6 | **Hard experiment freeze 2026-09-20**; everything after is writing | Writing is the bottleneck: 4 chapters are lorem ipsum. |
| D7 | Send examiner/supervisors a **one-paragraph scope-change notice** in W1 — notification, not a request | Cheap insurance; does not block anything. You do not wait for a reply. |

---

## 3. New title and research questions

**Title (proposed):**

> **Quantifying the Achievable Gain from Learning Nonlinear-MPC Parameters
> under Model Mismatch — A Study on Frenet-Frame Vehicle Motion Control**

Keeps: MPC, RL, learning, vehicle control, model mismatch. Drops: torque vectoring,
over-actuated, "comparative study" — all three unsupported by the work.

**RQ1 (the ceiling).** How large is the achievable performance gain from adapting NMPC
parameters online, as a function of plant/model mismatch magnitude — and where does it cross
the measurement noise floor?

**RQ2 (what to adapt).** Under a given mismatch, does more of that gain live in the **cost
weights** or in the **prediction-model parameters**?

**RQ3 (what a learner captures).** How much of the measured ceiling does a state-of-the-art
differentiable-MPC RL method (SAC-FOP) actually capture, and what mechanisms limit it?

**Contribution statement (write this in the Introduction verbatim):**
*a reusable protocol for measuring the achievable gain of MPC parameter adaptation; the first
empirical mismatch–gain curve on a public MPC+RL benchmark; the finding that gain is
concentrated in model parameters under parametric mismatch and in cost weights only under
structural mismatch; and a documented catalogue of six mechanisms by which MPC+RL training
silently fails.*

---

## 4. Where the existing work lands (nothing is wasted)

| Existing | New role |
|---|---|
| exp04 Q[0] sweep | Ground-truth landscape; §Results R1; defines the Q[0] grid |
| exp01/02/03 curriculum | RL-vs-MPC at m≈0 → the **control condition** of RQ1 |
| exp05, exp06 (q0_only), 200k run | §Results R5 + failure-mode catalogue (reward flatness, crash cliff, critic horizon) |
| exp07 **E3** | **Direct prototype of the core experiment** — generalise, don't rewrite |
| exp07 E1/E1b/E2 | Bounds the *state-dependent* variant: no within-lap gain; sieve-shaped feasible set; weight needs no bandwidth. Justifies restricting RQ1 to constant/per-episode weights |
| exp08 lap-constant Q[0] | The lr-limited-actor result; RQ3 Run B |
| cartpole 200k (0.84→19.5/20) | **Positive control** — proves the shared machinery learns when the prize is large |
| `src/ev_tv/` | RQ1 scale-generalisation check (E-D) |
| `notes/part3` mechanisms | Discussion chapter + Appendix failure catalogue |

The E1b **sieve** result (7 feasible/infeasible transitions over Q[0] ∈ [0.155, 0.215];
0.1796 crashes, 0.1797 completes) is an independent empirical confirmation of exactly why
[Bethge et al., *Safe RL-driven Weights-varying MPC*, arXiv:2402.02624] restrict weight
learning to a **discrete BO-pre-optimised catalogue** instead of a continuous box. Cite it
there — it turns your crash data into a dialogue with the literature.

---

## 5. New experiments

Measured throughput basis: E3 ran 220 laps in ~96 min (dir mtimes 11:20→12:56) ⇒ **~26 s/lap**.

### E-A · Ceiling vs mismatch magnitude — **the backbone**
New `scripts/race_car/exp09_ceiling_vs_mismatch.py`, generalising `exp07_e3_plant_sweep.py`.

- Mismatch magnitude `m ∈ {0.00, 0.05, 0.10, 0.20, 0.40}`; plant scales on `(Cm1, Cr0, Cr2)`
  drawn uniformly in `[1−m, 1+m]`, fixed seed, K=12 plants (m=0 → K=1, exact control).
  MPC always keeps nominal params. Reuse `make_mismatched_env` (`sac_race_car_mixin.py:137`).
- Per plant: sweep Q[0] over a 15-point grid spanning the calibrated box `[0.01, 0.17]`.
- Aggregates (E3's A/B, plus an untuned reference):
  - `A(m)` = mean over plants of that plant's **own best** score → oracle per-plant adaptation
  - `B(m)` = max over Q0 of the **mean** score across plants → best single shared constant
  - `C(m)` = mean score at the default `Q0 = 0.10` → untuned fixed MPC
  - **`ceiling(m) = A(m) − B(m)`**, `total_gap(m) = A(m) − C(m)`
- Convert score→seconds via the measured score-per-second slope (E3 already does this).
- **Noise floor** = `max(dt = 0.02 s, per-config scatter)`, plotted as a shaded band. State
  grid aliasing explicitly (E1b: outcome is not smooth in Q[0] near the edge).

Cost: 5 × 12 × 15 ≈ 900 laps ≈ **6.5 h**, one overnight.
**Signature figure:** x = m, y = lap time; three curves (untuned / best-shared / oracle),
shaded noise floor, annotated crossing `m*`.
**Either outcome is a result:** if the ceiling never clears the floor, the answer is "on this
benchmark cost-weight adaptation is worth nothing at any realistic mismatch" — which is a
clean claim and motivates RQ2.

### E-B · What to adapt: cost weight vs model parameter — **highest-value single result**
Add `param_interface="cm1_only"` to `leap_c/examples/race_car/acados_ocp.py`, exact structural
analogue of the existing `q0_only` branch (L122–168) that you already wrote. Difference: the
learnable `AcadosParameter` must be threaded into the **dynamics** expression in
`bicycle_model.py` rather than the cost, so the model factory reads `Cm1` from the parameter
manager instead of the `RaceCarDynamicsParameters` dataclass. Register as controller
`race_car_cm1`. Verify before use exactly as q0_only was: build, `diag(W)` unchanged, forward
+ backward, `du/dCm1` nonzero across the box.

Oracle version — **no RL needed, and this is the headline** — same sweep as E-A but over the
MPC's *believed* `Cm1`, same plants. Compare `A_model(m)` against `A_cost(m)`.

Expected (and falsifiable): under parametric mismatch the model parameter recovers nearly all
the loss because it can cancel the error exactly; the cost weight recovers only part.
Design recommendation that falls out: **if your mismatch is parametric, learn the model, not
the weights.** Cost ≈ **6.5 h** + 1–2 days building/verifying the interface.

### E-C · Structural mismatch — closes the argument
Add an **unmodelled first-order actuator lag** to the plant only: filter the applied control
in `env.py:step` with `τ ∈ {0, 20, 40, 80} ms`; MPC unaware. ~20 lines, one knob, a
*qualitatively different* mismatch (unmodelled dynamics, not a wrong parameter).

Re-run both sweeps on this axis. Prediction worth stating in advance: model-parameter
adaptation **cannot** help here (no parameter represents lag), while cost-weight adaptation
**can** (lower Q[0] = less aggressive = more lag-tolerant). If it holds, RQ2's answer becomes
conditional and complete: *cost weights are the right thing to learn precisely when the
mismatch is structural.* Cost: 4 × 12 × 15 ≈ 720 laps ≈ **5 h**.

### E-D · Full-size EV reproduction — **designated cut** if behind
Port only the ceiling-sweep loop to `src/ev_tv/` (pure MPC rollouts; no leap-c trainer, no
RL). Reuse `reference/spline_track.py` (LMS geometry × scale), `vehicle/params.py`
(`from_default_vehicle`), `controllers/frenet_mpc.py`, `envs/circle_env.py`. Recalibrate the
Q[0] grid so laps complete. Show the ceiling-vs-mismatch curve has the same *shape* at
passenger-vehicle scale. Cost ≈ 4–5 days coding + ~4 h compute.

### E-E · RL against the measured ceiling (RQ3) — 2 runs, both launched by Sep 10
- **Run A** — SAC-FOP `race_car_q0` at `m = m_high` (where E-A's ceiling is largest).
  Report *fraction of ceiling captured*, judged on the **mean** of trained validations against
  the noise floor, never best-of-N vs a deterministic baseline.
- **Run B** — exp08 lap-constant Q[0] with the `lr_pi` fix. **First spend one day on the
  20k diagnostic before committing 20 h:** `q0_greedy.csv` shows the actor climbed
  `mlp_mean` 0 → 0.337 by 10k and then **reversed to 0.258 by 20k**, plateauing at
  `Q0 ≈ 0.028` instead of the pre-registered 0.0445–0.0812. Something turned the gradient
  around — check `alpha`/entropy and critic `q` in `loss_log.csv` first. If the cause is not
  clear in a day, drop Run B and report the plateau as the RQ3 rate-limit result.

Both frozen 2026-09-20 whatever state they are in. "RL captured 0 % of a real ceiling" is a
publishable answer when the ceiling itself is measured.

---

## 6. Thesis outline, page budget, and sources

| Ch | Pages | Source | Work |
|---|---|---|---|
| 1 Introduction | 6 | new | motivation, gap, RQ1–3, contributions, outline |
| 2 Theory | 16 | `include/Theory.tex` (842 ln, real) | **add citations (currently zero)**; delete template §Others/§Source code listing/§To-do note (L828–841); fill the 3 empty stubs at L691–693; clear 6 `\todo{}`; fix `criteriopn/kniematic/framwork/funxtion/gradiant`, `$s_ref$`, "cost-value"→**action-value** |
| 3 Method | 14 | `notes/part2_technical.tex` + **new** | platform & models; OCP; parameterisation; differentiable MPC; SAC-FOP; **§mismatch protocol, §ceiling metric, §evaluation protocol + noise floor** ← the methodological contribution, new writing |
| 4 Results | 16 | `notes/part4_experiment_log.tex` (939 ln, exp01–E3 already written) + E-A…E-E | R1 landscape · R2 ceiling(m) · R3 what-to-adapt · R4 structural · R5 RL vs ceiling · R6 EV scale check |
| 5 Discussion | 6 | `notes/part3_weekly_log.tex` | when weight learning is worth it; why prior work reports gains; limitations; outlook (TV, CarMaker, safety filter) |
| 6 Conclusion | 3 | new | |
| Abstract | 1 | new, **write last** | |
| Appendix | — | part3 + part5 | reward-design derivation; full sweep tables; **failure-mode catalogue** |

**Bibliography: 16 → ~35 entries.** Must-add, verified current:
- Reiter, Hoffmann, Reinhardt, Diehl et al., *Synthesis of MPC and RL: survey and
  classification*, Annual Reviews in Control **61** (2026) — structure Ch. 2 around its taxonomy
- Frey, Baumgärtner, Diehl, *Differentiable Nonlinear Model Predictive Control*,
  arXiv:2505.01353 (2025) — the sensitivity theory leap-c implements
- Bethge et al., *Safe RL-driven Weights-varying MPC*, arXiv:2402.02624 — the E1b foil
- *Stability-informed Bayesian Optimization for MPC Cost Function Learning*, arXiv:2404.12187
  — BO is the standard practical alternative to RL for weight tuning; name it in Related Work
  and say why you did not need it (1-D box ⇒ grid ≈ oracle)
- Liniger, Domahidi, Morari (2015), 1:43 ORCA platform — **cite this to legitimise the scale**
- leap-c framework + acados + CasADi (2 already in bib)

**The failure-mode catalogue is a contribution, not an apology.** Six mechanisms, each with
quantitative evidence already in your notes: critic-horizon starvation (ratio 0.03 → 1.25 fix);
fixed-distance-track reward flatness; a −262 crash cliff 30× the +8 speed prize sitting inside
the box; lr-bounded actor travel (1.71e-4/update ⇒ 126k steps just to reach the baseline);
`ckpt_modus="best"` writing zero checkpoints when the untrained policy is near-optimal; and
the best-of-N-vs-deterministic selection artifact you caught before it became a false claim.
Practitioners need this. Write it as a table.

---

## 7. Schedule (Aug 24 → Oct 31)

Back-planned from: report to examiner **Oct 10**, presentation late Oct, final upload Oct 31.

| Week | Dates | Experiments | Writing |
|---|---|---|---|
| **W1** | Aug 24–30 | generalise E3 → `exp09`; **launch E-A** | Introduction + RQs; retitle; **book presentation slot**; send scope notice |
| **W2** | Aug 31–Sep 6 | E-A results + signature figure; build & verify `cm1_only`; **launch E-B** | Method §mismatch protocol, §ceiling metric, §noise floor |
| **W3** | Sep 7–13 | E-B results; add actuator lag → **launch E-C**; **launch RL Run A**; diagnose exp08 reversal | Method §platform/models/OCP (port part2) |
| **W4** | Sep 14–20 | E-C results; Run B or drop it. **★ Sep 20 HARD EXPERIMENT FREEZE** | Theory chapter repair (citations, todos, template junk, stubs) |
| **W5** | Sep 21–27 | E-D full-size EV **or cut** | Results R1–R3 |
| **W6** | Sep 28–Oct 4 | — | Results R4–R6 + Discussion |
| **W7** | Oct 5–11 | — | Conclusion, Abstract, Intro final pass, full build. **★ Oct 10 → examiner** |
| **W8** | Oct 12–18 | — | revisions, figure polish, opposition prep |
| **W9** | Oct 19–25 | — | presentation prep + **presentation** |
| **W10** | Oct 26–31 | — | final corrections + upload |

**Cut order if late:** E-D → Run B → E-C → (never) E-A/E-B.
**Non-negotiable:** Sep 20 freeze; Oct 10 to examiner.

Build gotcha to respect: no `epstopdf` on this box (logos pre-converted to PDF); `Main.tex`
uses `subfiles` + multi-level `\graphicspath` so each chapter compiles alone. Share
`include/Theory.pdf` alone, never `Main.pdf`, until the lorem ipsum is gone.

---

## 8. Risks

| Risk | Mitigation |
|---|---|
| Ceiling never clears the noise floor at any m | That **is** the RQ1 answer; E-B/E-C carry the thesis. Pre-register this so it does not read as salvage |
| `cm1_only` interface fights the model factory | Timebox to 2 days. Fallback: sweep the *plant* parameter the MPC believes by rebuilding the OCP per grid point — slower, zero new code, same oracle answer |
| RL runs fail again | Already assumed. Ceiling is measured without them |
| Writing volume (4 lorem-ipsum chapters) | This is the true bottleneck — hence the Sep 20 freeze and 6 weeks of writing |
| Examiner objects to the scope change | W1 notification; the RQs are a *sharpening* of proposal RQ3 (robustness under modelling error), not an abandonment. Say that explicitly |
| 1:43 scale questioned at defence | Cite Liniger et al.; E-D is the direct answer; state it in Limitations regardless |

---

## 9. Verification

- **E-A correctness:** at `m = 0` all K plants are identical ⇒ `ceiling(0) ≡ 0` exactly. If it
  is not, the plant-draw or the aggregation is wrong. Second check: E-A restricted to E3's
  original spread must reproduce **A = +126.4, B = +117.0, shared Q0 = 0.150, 6.408 vs
  6.454 s** from `exp07_e3_plant_sweep.csv`.
- **Lap validity:** every lap counted must satisfy `terminated=1 AND violation=0 AND
  reversing=0`. A *backwards* lap counts as a completed success in this env — screen with the
  `v<0` fraction and Theil-Sen, not `polyfit`.
- **`cm1_only`:** `diag(W)` bit-identical to `q0_only`; controller returns identical actions at
  default params; `du/dCm1` nonzero across the box; generated code lands in
  `output/controller_code/race_car_cm1/`.
- **Never** compare a stochastic policy's best-of-N against a deterministic MPC baseline.
  Compare means, state the 0.02 s quantum and the scatter.
- **Reading logs:** every `loss_log.csv` column is a 10 000-step moving average — never read
  within-episode variation off it. `zero_dudp_perc` is the **non**-zero du/dp fraction
  (≈1.0 = healthy). Use `sys.orig_argv` in the acados re-exec preamble or `python -u` is eaten.
- **Thesis build:** `latexmk -pdf Main.tex` clean; zero `\todo{}`; zero lorem ipsum; every
  chapter has `\cite{}`; `Main.pdf` ≥ 60 pp before Oct 10.

---

## 10. If you accept this, the first three actions would be

1. `cp scripts/race_car/exp07_e3_plant_sweep.py scripts/race_car/exp09_ceiling_vs_mismatch.py`
   and lift `m` out as the outer loop. Launch it overnight. **This is the cheapest possible
   test of the whole reframe** — one night of CPU tells you whether the ceiling curve exists.
2. Rewrite `include/Introduction.tex` from lorem ipsum to the RQ set in §3.
3. Book the presentation slot; send the one-paragraph scope notice.

Step 1 is reversible and costs nothing but a night. If `ceiling(m)` turns out flat and boring,
you have lost one night and gained a hard negative bound — and §2 D1 gets revisited before any
writing is committed to it.
