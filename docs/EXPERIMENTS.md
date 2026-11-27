# Experimental design

Written before the evaluation runs; deviations are listed at the end.

## Questions

1. **Q1 (perception).** Does uncertainty-aware perception (watchdog + queue filter + degradation ladder) reduce
   delay compared with using raw camera counts, for the same decision rule? (`ua_actuated` vs `actuated`,
   `ua_mp_pcu` vs `mp_pcu`)
2. **Q2 (estimator vs fallback).** Is the queue filter worth more than a simple "fall back to fixed-time when a
   camera fails" rule? (`ua_mp_pcu` vs `mp_pcu_fallback`)
3. **Q3 (PCU).** Does weighting by PCU instead of counting vehicles change max-pressure's delay? (`mp_pcu` vs
   `mp_count`) Does the choice of PCU table matter? (Indo-HCM 2017 vs IRC:106-1990)
4. **Q4 (adaptive at all).** When does adaptive control beat a Webster plan, and when does it not?
5. **Q5 (robustness).** How does each controller degrade under camera dropouts, outages, frozen frames, glare and
   a short field of view?
6. **Q6 (safety).** Does any configuration ever produce a conflicting display or exceed the max-red bound?

## Controllers (factorial design)

| | raw camera counts | + fallback only | uncertainty-aware (SIGNAL-SENSE) |
|---|---|---|---|
| fixed-time (Webster) | `fixed_time` (uses no camera) | | |
| actuated (gap-out) | `actuated` | | `ua_actuated` |
| max-pressure, counts | `mp_count` | | |
| max-pressure, PCU | `mp_pcu` | `mp_pcu_fallback` | `ua_mp_pcu` |

Hyper-parameters were tuned on **held-out seeds 900-904** with perfect cameras (`signalsense experiments --suite
tune`): max-pressure margin 15 PCU and 10 s slots; actuated gap 2 s and maximum green 45 s. Evaluation seeds never
influenced any parameter.

## Scenarios

| name | demand (flow ratio Y) | survey used by Webster and priors | what it represents |
|---|---|---|---|
| `moderate` | 0.60, main/minor 60/40 | exact | ordinary peak, plan up to date |
| `heavy` | 0.72, main/minor 60/40 | exact | heavy peak, mid-period over capacity |
| `drift` | 0.66, main/minor 50/50 | 0.66 with 60/40 | side-road traffic grew since the survey; the realistic case |

Every scenario is a 30-minute period with a peaked profile (0.75× → 1.25× → 0.75× of the mean) plus 5 minutes for
queues to clear, default Indian mix, 20/60/20 turning split, pedestrian calls at 1 per 120 s per crossing.
Camera model for the main suite: the `prior` model (`configs/sensor/prior.yaml`).

## Sweeps (drift scenario, one factor changed at a time)

| level | change from the nominal camera |
|---|---|
| perfect cameras | whole 300 m approach visible, no errors (upper bound) |
| random dropouts | 30% stationary downtime, mean outage 60 s, every camera independently |
| 2 cameras dead | N and E cameras black from minute 10 to 20 |
| 1 camera frozen | E camera repeats its last frame from minute 10 to 20 |
| glare | E camera at 30% of its normal recall for the whole run (undetectable by design) |
| short view | 30 m field of view instead of 60 m |

## Metrics

Primary (pre-registered): **mean delay per vehicle** = SUMO time loss + insertion delay; vehicles that never got
onto the road are charged their whole wait. Secondary: 95th-percentile and maximum delay, throughput (PCU/h
crossing the stop line during the demand period), stops per vehicle, CO2 per vehicle (HBEFA via SUMO), Jain
fairness of per-approach mean delay, longest red, phase changes, SUMO teleports, time share in each mode,
shield interventions, conflict-monitor violations.

## Statistics

* Paired design: the same seed gives identical arrivals and pedestrian calls to every controller.
* Per comparison: median paired difference with a 95% percentile bootstrap interval (10,000 resamples), exact
  Wilcoxon signed-rank test, matched-pairs rank-biserial effect size, and the count of seeds favouring A.
* Multiplicity: Holm correction over the 24 pre-registered main comparisons (8 questions × 3 scenarios), over
  the 4 PCU-table comparisons, and within each sweep level (3 comparisons).
* With 15 pairs the smallest exact two-sided p-value is 2/2¹⁵ ≈ 6 × 10⁻⁵, which can survive Holm over 24 tests.
  With 8 pairs it is 0.0078: sweep results are exploratory and are reported with intervals.

## Reproduce

```bash
bash run.sh experiments          # main, sweeps, pcu, then the report (about an hour on 2 cores)
python -m signalsense experiments --suite tune    # the tuning grids (held-out seeds)
python -m signalsense report     # regenerate docs/RESULTS.md and results/headline.json
```

Every row in `results/*.csv` records the config hash, git commit, SUMO version and Python version.

## Deviations from the plan (and why)

1. **Network fix, full re-run.** The first launch exposed SUMO junction gridlock (ADR-008/009). All results were
   discarded and every suite was re-run on the fixed network.
2. **Fewer seeds and sweep levels** (ADR-013): 15 main seeds instead of 20, 8 sweep seeds instead of 10, six sweep
   levels instead of ten. Decided before any result of the final run was seen.
3. **Second SIGNAL-SENSE variant.** `ua_actuated` was added after tuning showed actuated control to be the
   strongest rule at an isolated junction (ADR-012), so the perception stack is tested with both rules.
4. **Second full re-run: stale libsumo data.** `test_runs_are_exactly_reproducible` caught that libsumo keeps
   context-subscription results across simulation restarts in the same process, so the first observation of a run
   described the previous run's last second. Fix: one fresh process per run. Every result was regenerated; all
   696 rows come from one commit (see Provenance in docs/RESULTS.md).
5. **Tuning confirmation re-run as its own suite** (`--suite confirm`, 81 runs on held-out seeds 902-904), with the
   textbook max-pressure setting added so the "switches too often" claim rests on data in `results/confirm.csv`.
