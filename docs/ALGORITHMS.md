# Algorithms: what, why, how, limits, and the questions judges ask

Each section: the problem, the method used, why this method, its limits, and alternatives that were considered.

---

## 1. The junction and its traffic (`sim/network.py`, `sim/calibrate.py`)

**Problem.** Indian urban traffic is heterogeneous (two-wheelers are about two thirds of vehicles) and lane-less:
two-wheelers and autos filter between larger vehicles. A lane-based simulator would queue them in single file.

**Method.**
* One isolated four-arm junction, **left-hand traffic** (`netconvert --lefthand`), 300 m approaches.
* Each approach is 9 m wide (three 3.0 m lanes) with SUMO's **sublane model** (`--lateral-resolution 0.8`).
  The lanes act as a lateral grid, not lane discipline: vehicles take any lateral position (`latAlignment=arbitrary`).
* Default mix 64.0% two-wheelers, 25.7% cars, 6.3% autos, 3.9% heavy (2.0% bus, 1.9% truck), the laneless
  heterogeneous mix of arXiv:2509.21745. Turning split 20% left / 60% straight / 20% right.
* **Split (approach-wise) phasing**: four phases, one per approach, as is common at Indian junctions. In left-hand
  traffic the right turn crosses the opposing flow, so serving each approach alone removes all conflicts.
* Demand is an explicit list of vehicles drawn by NumPy from the run seed (non-homogeneous Poisson by thinning,
  with a peaked profile 0.75× → 1.25× → 0.75× over the period). The same seed therefore gives every controller
  identical arrivals: this is what makes the paired tests valid.

**Calibration.** Saturation flow is *measured*, not assumed: a long red builds a standing queue on one approach,
and the PCU discharged in green seconds 5-45 is counted over 8 saturated cycles. Result: **4651 PCU/h**, which is
**1.6% below** the Road Research Laboratory formula used in Indian practice (s = 525·W = 4725 PCU/h for W = 9 m).
The Webster baseline uses this measured value, so it is tuned to the simulator, not to a textbook constant.

**Two SUMO fixes worth knowing (ADR-008, ADR-009).** Early runs collapsed: a turning vehicle still inside the
junction box when its phase ended stopped at an internal yield point and yielded to the next phase, which was
in turn blocked by it, and so on round the junction. Because no two approaches ever have green together under
split phasing, every connection is marked `pass` (vehicles in the box clear it instead of yielding), and SUMO's
`--ignore-junction-blocker 10` lets a vehicle edge round a blocker that has stood still for 10 s. The blocker
rule changes nothing in runs that do not gridlock (checked bit-for-bit); the `pass` change alters the network, so
the calibration and every result were regenerated after it.

**Limits.** One junction, no network effects, no pedestrians as agents, no buses stopping, no wrong-way or
U-turning vehicles. The sublane model approximates lane-less behaviour; it is not calibrated against Indian
trajectory data.

---

## 2. Camera error model (`sensing/sensor_model.py`)

**Problem.** The controller must be tested against the errors a real CCTV pipeline makes, not against perfect
counts.

**Method.** Each approach has one camera. Every second it reports what a detector + tracker + line counter would:

| Error | Model | Parameter |
|---|---|---|
| limited view | only vehicles within `fov_m` of the stop line are visible | 60 m (prior) |
| missed detections | each vehicle detected with probability recall(class) × global scale × camera scale × glare | per class |
| class confusion | a detected vehicle is labelled as another class with given probabilities (changes PCU) | e.g. auto→car 10% |
| false positives | Poisson number of phantom vehicles per second | 0.05/s |
| dropout | two-state Markov chain; `p_fail = d·p_rec/(1−d)`, `p_rec = 1/mean_outage` gives stationary downtime `d` | 1%, 60 s |
| frozen frames | the camera repeats its last frame | fault |
| latency | frames delivered `latency_s` steps late | 1 s |

Box positions and speeds carry Gaussian jitter (0.3 m, 0.3 m/s) as real detections do, which is also what lets a
frozen frame be recognised. Each camera has its own random stream derived from the run seed.

**Prior vs measured.** The default values in `configs/sensor/prior.yaml` are *assumptions*. Running
`scripts/fit_sensor_model.py` on labelled CCTV images (UVH-26) measures recall, confusion and false-positive rate
and writes `configs/sensor/measured.yaml`, which every experiment then uses automatically. The sweeps vary each
parameter over a wide range, so conclusions do not hinge on the prior.

---

## 3. Camera watchdog (`sensing/watchdog.py`)

| Check | Trigger | Result |
|---|---|---|
| no data | 2 s without a frame | FAILED |
| frozen | identical non-empty frame content for 10 s | FAILED |
| implausibly empty | nothing seen for 45 s while the design arrival rate predicts ≥ 4 vehicles | SUSPECT |
| recovery | 15 s of good frames | back to OK |

For real video, `vision/frame_health.py` adds image-level checks (black, overexposed, unchanged 64-bit average hash).

**Limit (measured, not hidden).** Partial degradation such as glare that cuts recall to 30% is **not detectable
from counts alone**. The glare sweep measures what that costs.

---

## 4. Queue filter (`estimation/queue_filter.py`)

**Problem.** Raw counts are biased (missed detections), truncated (queues longer than the camera's view) and
sometimes missing (dropouts). A controller that reads a dead camera as "empty approach" starves it.

**Method.** A scalar Kalman filter per approach on a vehicle-conservation model, in PCU:

```
predict:  x⁻ = x + inflow − outflow                      P⁻ = P + Q
update:   K = P⁻ / (P⁻ + R)    x = x⁻ + K (z − x⁻)       P = (1 − K) P⁻
confidence = P_ref / (P_ref + P)
```

* `z` = Σ PCU(class) / recall(class) over detections: **de-biased** with the detector's measured recall.
* inflow = vehicles counted crossing the far edge of the view, *while the camera is healthy and the queue is
  inside the view*; otherwise the learned arrival rate λ.
* λ is an EWMA (τ = 300 s) of that far-edge count **during red only**. During green the far-edge count sees the
  upstream queue discharging at saturation flow, which would bias λ upwards (found while debugging; ADR-011).
* outflow = vehicles counted crossing the stop line while healthy; otherwise saturation flow while green.
* **Censoring.** If a stopped vehicle is within 8 m of the far edge, the queue may continue beyond the view and
  `z` is only a lower bound. The update then only raises `x` to `z`; it never pulls it down.
* **Dead reckoning.** When the camera is not trusted there is no update; `x` follows the model and `P` grows by
  `Q_model` each second, so confidence falls smoothly instead of the approach suddenly reading as empty.

**Why a Kalman filter and not a neural network?** Every term has a physical meaning a judge can check, it works
from the first second with no training data, and its uncertainty is explicit. A learned estimator would need
labelled queue data we do not have.

**Limits.** Scalar state; a fixed process-noise schedule; unknown extra degradation (glare) biases `z` downwards.

---

## 5. Decision rules (`control/`)

### Webster fixed-time
Cycle `C₀ = (1.5 L + 5)/(1 − Y)`, capped at 120 s; greens proportional to the critical flow ratios
`yᵢ = qᵢ / s`, never below minimum green. Lost time per phase = intergreen (amber + all-red), the HCM convention
when start-up loss and end gain are both 2 s. **Flows come from the design survey**, which in the `drift`
scenario is out of date: exactly the situation that adaptive control is sold to fix.

### Actuated (gap-out)
Cyclic order N → E → S → W. After minimum green, the green is extended while the camera's "virtual loop" zone
(0-30 m from the stop line) keeps seeing moving vehicles; it ends after a 2 s gap or at 45 s. Tuned on held-out
seeds (gap 2/3/4 s × max green 30/45/60 s).

### Max-pressure
Pressure of a phase = PCU (or vehicle count) waiting on its approach; the downstream term of Varaiya's original
formulation is dropped because the exits of an isolated junction never back up in these scenarios. Slotted:
re-evaluate every 10 s, switch only if the best phase beats the current by 15 PCU. **Why the margin matters:**
a switch costs one 6 s intergreen in which the junction discharges nothing; the tuned margin (≈ 2 × saturation
flow × intergreen) makes the rule account for that lost time. With a 2 PCU margin and 5 s slots it changed phase
far more often than Webster and lost to it even with perfect cameras (switch counts per candidate are in
`results/confirm.csv` and docs/RESULTS.md). A "gap-out + max-pressure phase choice" hybrid was
also tuned and rejected: acyclic service left some approaches waiting until the shield's max-red rule.

### What changes with SIGNAL-SENSE
The decision rule is unchanged. What changes is the input: filtered estimates instead of raw counts, a watchdog,
and the degradation ladder. For an approach whose camera is not trusted, the actuated rule serves the
*estimated* load instead of gapping out at minimum green.

---

## 6. Safety shield (`safety/shield.py`) and the max-red guarantee

Each second the shield takes whatever the controller returned and applies, in order:

1. invalid request (wrong type, out of range) → treat as "hold", count an intervention;
2. green shorter than minimum (7 s, or the 19 s pedestrian minimum when a call is pending) → hold;
3. any other phase red for at least the **starvation trigger** → switch to the most-starved phase;
4. green at maximum (60 s) → switch (to the requested phase, else the longest-red one);
5. otherwise obey the request.

Every switch inserts amber (3 s) then all-red (3 s). Flash is latched by the conflict monitor or the mode manager
and only an operator can clear it.

**Claim: no phase is ever red longer than `max_red` (200 s).** Let `n` = 4 phases, `g` = worst-case minimum
green (19 s with a pedestrian call), `I` = intergreen (6 s). The trigger is `T = max_red − (n − 1)(g + I) = 125 s`.

*Proof sketch.* Suppose phase q reaches red time T at time t₀. From then on, at every decision point the shield
serves the most-starved phase before any request. Before q is served, at most (a) the current green finishes its
minimum (≤ g) and clears (I), and (b) each of at most n − 2 other phases that are even more starved gets one
minimum green plus intergreen. Every one of these slots lasts at most g + I and there are at most n − 1 of them,
so q is green by t₀ + (n − 1)(g + I), i.e. its red is at most T + (n − 1)(g + I) = max_red. ∎

`ShieldParams` refuses any configuration where `T ≤ 0`, and `test_safety_invariants_hold_for_any_controller_output`
checks the bound (and every other rule) on thousands of random and adversarial request sequences.

---

## 7. Conflict monitor (`safety/conflict_monitor.py`)

Modelled on the NEMA TS2 malfunction management unit: independent of the shield, keeps its own history, checks
only what is displayed. Phase level: two phases lit together, green straight to red, short amber, short all-red,
short green, partial flash. **Link level:** two SUMO links that the network geometry marks as foes (sumolib's
junction foe table) permitted at the same time, which catches a wrong link-to-phase mapping that the phase-level
checks would miss. Any violation latches flashing operation (IRC:93: flashing amber on the major road, flashing
red on the minor road).

---

## 8. Degradation ladder (`safety/modes.py`)

`ADAPTIVE` (all cameras OK) → `DEGRADED` (≤ 1 camera failed; the filter dead-reckons it) → `FIXED_TIME`
(2 or more failed, or the controller raised an exception: held for 60 s) → `FLASH` (conflict monitor).
Demotion is immediate; promotion needs 30 s of continuous good health, so a flickering camera cannot make the
junction oscillate. The `mp_pcu_fallback` ablation uses the same ladder with threshold 0 (any failure → Webster).

---

## 9. Vision pipeline (`vision/`, `scripts/count_video.py`, `scripts/fit_sensor_model.py`)

* **Detector:** Ultralytics YOLO26n (CPU-friendly, NMS-free head). Optional extra, AGPL-3.0.
* **Tracker:** BoT-SORT by default (camera-motion compensation helps with pole sway); ByteTrack selectable.
* **Counting:** one ROI polygon per approach (whole carriageway: no per-lane counting in lane-less traffic),
  an oriented far line (entries) and stop line (exits); each track counted once per line.
* **Geometry:** a ≥ 4-point homography (DLT, no OpenCV needed) maps the box's bottom-centre to metres upstream
  of the stop line; without it, a rough row-based interpolation is used.
* **Output:** the same `CameraFrame` the simulator produces, so perception and control run unchanged.
* **Measuring the error model:** greedy IoU ≥ 0.5 matching against labelled boxes gives per-class recall,
  confusion and false positives per image → `configs/sensor/measured.yaml`.

**Smoke test on real footage** (Intel sample video, CC BY 4.0, overhead car-park lane): stock COCO YOLO26n
counted **1 of 4** cars crossing the line and labelled a car seen from directly above as *cell phone* (0.90).
This is the viewpoint domain gap (see `docs/figures/domain_gap_overhead.jpg`) and the reason the project insists
on fine-tuning on CCTV-viewpoint data (UVH-26 reports 8.4-31.5% higher mAP than COCO weights) and on *measuring*
the camera error model instead of assuming it. CPU inference: 58 ms per frame median on a shared 2-vCPU cloud VM.

---

## Questions judges ask about the algorithms

| Question | Short answer |
|---|---|
| Why not reinforcement learning? | No documented field deployment of RL signal control; detection uncertainty is the first barrier named in the deployment literature. Our contribution is making any rule robust to bad sensing; RL can be dropped in behind the same shield. |
| Is max-pressure optimal? | Throughput-optimal under idealised assumptions (Varaiya 2013). Not delay-optimal, and it ignores lost time, which is why it needed a margin. |
| Why PCU? | Saturation flow is in PCU/h; a queue of 30 two-wheelers is not the same load as 30 cars. The experiments test whether that matters (`mp_pcu` vs `mp_count`). |
| What if the AI is wrong? | It can only propose. The shield's rules and the independent monitor do not depend on it; tests feed it garbage. |
| How do you know the shield works? | A proof sketch for max-red, plus property-based tests over arbitrary controller output, plus zero monitor violations in every experiment run. |
