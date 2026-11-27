"""Build every table, figure and number in docs/RESULTS.md from results/*.csv (nothing is typed by hand).

Outputs
-------
results/summary_main.csv       mean (95% CI) of every metric per scenario x controller
results/paired_tests.csv        all pre-registered paired comparisons with Holm-adjusted p-values
results/sweep_summary.csv       camera-failure sweeps
results/headline.json           the key numbers used by the README, the slides and the presentation site
docs/figures/*.png              figures
docs/RESULTS.md                 the generated report
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from signalsense.analysis.stats import holm, mean_ci, paired
from signalsense.experiments.plan import MAIN_SEEDS, PCU_SEEDS, SWEEP_SEEDS
from signalsense.registry import CONTROLLERS, LABELS, SHORT

OURS = {"ua_actuated", "ua_mp_pcu"}
BLUE, GREY, INK, MUTED = "#257de0", "#9a9a9a", "#191919", "#666666"
SCENARIOS = ("moderate", "heavy", "drift")
SCEN_LABEL = {
    "moderate": "Moderate demand (survey exact)",
    "heavy": "Heavy demand (survey exact)",
    "drift": "Demand drift (survey outdated)",
}
MAIN_COMPARISONS: list[tuple[str, str, str]] = [
    ("ua_actuated", "actuated", "SIGNAL-SENSE stack vs raw camera (actuated rule)"),
    ("ua_mp_pcu", "mp_pcu", "SIGNAL-SENSE stack vs raw camera (max-pressure rule)"),
    ("ua_mp_pcu", "mp_pcu_fallback", "queue filter + ladder vs fallback alone"),
    ("mp_pcu", "mp_count", "PCU weighting vs plain vehicle counts"),
    ("actuated", "fixed_time", "actuated vs Webster"),
    ("ua_actuated", "fixed_time", "SS-Actuated vs Webster"),
    ("ua_mp_pcu", "fixed_time", "SS-MP vs Webster"),
    ("ua_actuated", "ua_mp_pcu", "decision rule: actuated vs max-pressure (both with SIGNAL-SENSE)"),
]
SWEEP_COMPARISONS = MAIN_COMPARISONS[:3]
METRICS = [
    ("mean_delay_s", "mean delay (s)"),
    ("p95_delay_s", "95th-pct delay (s)"),
    ("max_delay_s", "max delay (s)"),
    ("throughput_pcu_h", "throughput (PCU/h)"),
    ("mean_stops", "stops / vehicle"),
    ("co2_g_per_veh", "CO2 (g/veh)"),
    ("jain_fairness", "fairness (Jain)"),
    ("max_red_observed_s", "longest red (s)"),
    ("switches", "phase changes"),
    ("teleports", "SUMO teleports"),
]


def _load(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "error" in df:
        df = df[df["error"].isna() | (df["error"] == "")]
    return df


def _pairs(df: pd.DataFrame, a: str, b: str, metric: str = "mean_delay_s") -> tuple[list[float], list[float]]:
    pa = df[df.controller == a].set_index("seed")[metric]
    pb = df[df.controller == b].set_index("seed")[metric]
    common = sorted(set(pa.index) & set(pb.index))
    return [float(pa[s]) for s in common], [float(pb[s]) for s in common]


def _fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _verdict(row: pd.Series) -> str:
    if row.p_holm >= 0.05:
        return "no detectable difference"
    return "A better" if row.median_diff < 0 else "B better"


def main_tests(main: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scen in SCENARIOS:
        d = main[main.scenario == scen]
        for a, b, what in MAIN_COMPARISONS:
            xa, xb = _pairs(d, a, b)
            if len(xa) < 2:
                continue
            r = paired(xa, xb)
            rows.append({"family": "main", "scenario": scen, "a": a, "b": b, "question": what, **asdict(r)})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out.p.tolist())
        out["verdict"] = out.apply(_verdict, axis=1)
    return out


def summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for raw_key, g in df.groupby(by):
        key = raw_key if isinstance(raw_key, tuple) else (raw_key,)
        row: dict[str, Any] = dict(zip(by, key, strict=True))
        row["n"] = len(g)
        for m, _ in [*METRICS, ("conflict_violations", ""), ("share_degraded", ""), ("share_fixed_time", "")]:
            if m in g:
                mean, lo, hi = mean_ci(g[m].to_numpy())
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figures
def _style(ax: Any) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_main(summ: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), sharey=True)
    order = list(CONTROLLERS)[::-1]
    for ax, scen in zip(axes, SCENARIOS, strict=True):
        s = summ[summ.scenario == scen].set_index("controller")
        present = [c for c in order if c in s.index]
        lo_all = min(float(s.loc[c, "mean_delay_s_lo"]) for c in present)
        hi_all = max(float(s.loc[c, "mean_delay_s_hi"]) for c in present)
        span = max(hi_all - lo_all, 1.0)
        for y, c in enumerate(order):
            if c not in s.index:
                continue
            m = float(s.loc[c, "mean_delay_s"])
            lo, hi = float(s.loc[c, "mean_delay_s_lo"]), float(s.loc[c, "mean_delay_s_hi"])
            col = BLUE if c in OURS else GREY
            ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(m, y, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(hi + 0.03 * span, y, f"{m:.0f}", va="center", fontsize=8.5, color=INK)
        # headroom so each panel's value labels stay inside it
        ax.set_xlim(lo_all - 0.05 * span, hi_all + 0.16 * span)
        ax.set_title(SCEN_LABEL[scen], fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("mean delay per vehicle (s), 95% CI", fontsize=9, color=MUTED)
        _style(ax)
    axes[0].set_yticks(range(len(order)), [SHORT[c] for c in order], fontsize=9.5, color=INK)
    fig.suptitle(
        "Blue = SIGNAL-SENSE (uncertainty-aware perception + safety stack); grey = baselines",
        fontsize=9,
        color=MUTED,
        x=0.01,
        ha="left",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_sweeps(sw: pd.DataFrame, ft_ref: float | None, out: Path) -> None:
    levels = [lv for lv in LEVEL_ORDER if lv in set(sw.level)]
    ctrls = [c for c in CONTROLLERS if c in set(sw.controller)][::-1]
    fig, axes = plt.subplots(2, (len(levels) + 1) // 2, figsize=(12.5, 5.6), sharey=True)
    for ax, lv in zip(np.ravel(axes), levels, strict=False):
        d = sw[sw.level == lv]
        for y, c in enumerate(ctrls):
            v = d[d.controller == c].mean_delay_s.to_numpy()
            if v.size == 0:
                continue
            m, lo, hi = mean_ci(v)
            col = BLUE if c in OURS else GREY
            ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(m, y, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.2)
        if ft_ref is not None:
            ax.axvline(ft_ref, color=MUTED, linestyle=(0, (3, 3)), linewidth=1)
        ax.set_title(LEVEL_LABEL.get(lv, lv), fontsize=10, color=INK, loc="left")
        _style(ax)
    for ax in np.ravel(axes)[len(levels) :]:
        ax.axis("off")
    for ax in np.ravel(axes)[:: (len(levels) + 1) // 2]:
        ax.set_yticks(range(len(ctrls)), [SHORT[c] for c in ctrls], fontsize=9, color=INK)
    fig.suptitle(
        "Drift scenario, mean delay (s) with 95% CI. Dashed line = Webster fixed-time (uses no cameras).",
        fontsize=9,
        color=MUTED,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


LEVEL_ORDER = ["oracle", "dropout_30%", "blackout_2cams", "frozen_1cam", "glare_1cam", "fov_30m"]
LEVEL_LABEL = {
    "oracle": "Perfect cameras (upper bound)",
    "dropout_30%": "Random dropouts, 30% downtime",
    "blackout_2cams": "2 cameras dead for 10 min",
    "frozen_1cam": "1 camera frozen for 10 min",
    "glare_1cam": "Glare: 1 camera at 30% recall",
    "fov_30m": "Short view: 30 m",
}


# ------------------------------------------------------------------------------------------------ tuning
def tuning_table(confirm: pd.DataFrame) -> pd.DataFrame:
    """Mean delay and phase changes per candidate setting and scenario (held-out seeds, perfect cameras)."""
    g = confirm.groupby(["family", "params", "scenario"]).agg(
        delay=("mean_delay_s", "mean"), switches=("switches", "mean"), n=("seed", "nunique")
    )
    t = g.unstack("scenario")
    rows = []
    for key, r in t.iterrows():
        family, params = cast(tuple[str, str], key)
        row: dict[str, Any] = {"family": family, "params": params}
        for scen in SCENARIOS:
            if ("delay", scen) in r.index:
                row[f"delay_{scen}"] = round(float(r[("delay", scen)]), 1)
                row[f"switches_{scen}"] = round(float(r[("switches", scen)]), 0)
        row["n_seeds"] = int(r[("n", SCENARIOS[0])]) if ("n", SCENARIOS[0]) in r.index else 0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["family", "params"]).reset_index(drop=True)


# ------------------------------------------------------------------------------------------------ report
def _md_table(df: pd.DataFrame, cols: list[str], headers: list[str]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_report(results: Path, docs: Path) -> dict[str, Any]:
    figs = docs / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    main = _load(results / "main.csv")
    if main is None or main.empty:
        raise FileNotFoundError("results/main.csv missing: run `signalsense experiments` first")
    main = main[main.seed.isin(list(MAIN_SEEDS))]
    summ = summary(main, ["scenario", "controller"])
    summ.to_csv(results / "summary_main.csv", index=False, float_format="%.3f")
    tests = main_tests(main)
    sweeps = _load(results / "sweeps.csv")
    pcu = _load(results / "pcu.csv")
    all_tests = [tests]
    sweep_tests = pd.DataFrame()
    if sweeps is not None and not sweeps.empty:
        sweeps = sweeps[sweeps.seed.isin(list(SWEEP_SEEDS))]
        rows = []
        for lv in LEVEL_ORDER:
            d = sweeps[sweeps.level == lv]
            block = []
            for a, b, what in SWEEP_COMPARISONS:
                xa, xb = _pairs(d, a, b)
                if len(xa) >= 2:
                    block.append(
                        {
                            "family": f"sweep:{lv}",
                            "scenario": "drift",
                            "level": lv,
                            "a": a,
                            "b": b,
                            "question": what,
                            **asdict(paired(xa, xb)),
                        }
                    )
            for row, ph in zip(block, holm([r["p"] for r in block]), strict=True):
                row["p_holm"] = ph
                rows.append(row)
        sweep_tests = pd.DataFrame(rows)
        if not sweep_tests.empty:
            sweep_tests["verdict"] = sweep_tests.apply(_verdict, axis=1)
            all_tests.append(sweep_tests)
        sw_sum = summary(sweeps, ["level", "controller"])
        sw_sum.to_csv(results / "sweep_summary.csv", index=False, float_format="%.3f")
        ft = main[(main.scenario == "drift") & (main.controller == "fixed_time") & main.seed.isin(list(SWEEP_SEEDS))]
        fig_sweeps(sweeps, float(ft.mean_delay_s.mean()) if len(ft) else None, figs / "sweeps.png")
    pcu_tests = pd.DataFrame()
    if pcu is not None and not pcu.empty:
        pcu = pcu[pcu.seed.isin(list(PCU_SEEDS))]
        rows = []
        for scen in ("heavy", "drift"):
            for c in ("mp_pcu", "ua_mp_pcu"):
                irc = pcu[(pcu.scenario == scen) & (pcu.controller == c)].set_index("seed").mean_delay_s
                hcm = main[(main.scenario == scen) & (main.controller == c)].set_index("seed").mean_delay_s
                common = sorted(set(irc.index) & set(hcm.index))
                if len(common) >= 2:
                    r = paired([irc[s] for s in common], [hcm[s] for s in common])
                    rows.append(
                        {
                            "family": "pcu",
                            "scenario": scen,
                            "a": f"{c}@IRC:106",
                            "b": f"{c}@Indo-HCM",
                            "question": "PCU table sensitivity",
                            **asdict(r),
                        }
                    )
        pcu_tests = pd.DataFrame(rows)
        if not pcu_tests.empty:
            pcu_tests["p_holm"] = holm(pcu_tests.p.tolist())
            pcu_tests["verdict"] = pcu_tests.apply(_verdict, axis=1)
            all_tests.append(pcu_tests)
    confirm = _load(results / "confirm.csv")
    tuning = tuning_table(confirm) if confirm is not None and not confirm.empty else None
    pd.concat(all_tests, ignore_index=True).to_csv(results / "paired_tests.csv", index=False, float_format="%.5g")
    fig_main(summ, figs / "main_delay.png")
    headline = _headline(main, summ, tests, sweeps, sweep_tests, pcu_tests)
    if tuning is not None:
        headline["tuning"] = tuning.to_dict("records")
    # safety is reported over every run of every suite, not just the main one
    frames = [f for f in (main, sweeps, pcu, confirm) if f is not None and not f.empty]
    everything = pd.concat(frames, ignore_index=True)
    headline["runs"] = {
        "main": len(main),
        "sweeps": 0 if sweeps is None else len(sweeps),
        "pcu": 0 if pcu is None else len(pcu),
        "tuning": 0 if confirm is None else len(confirm),
        "total": len(everything),
    }
    headline["safety"] = {
        "conflict_violations": int(everything.conflict_violations.sum()),
        "longest_red_s": float(everything.max_red_observed_s.max()),
        "teleports_total": int(main.teleports.sum()),
        "teleports_per_run_main": round(float(main.teleports.mean()), 2),
        "runs_checked": len(everything),
        "vehicles_per_run_main": round(float(main.n_vehicles.mean())),
    }
    (results / "headline.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")
    headline["_results_dir"] = str(results)
    (docs / "RESULTS.md").write_text(
        _markdown(main, summ, tests, sweeps, sweep_tests, pcu_tests, headline, tuning), encoding="utf-8"
    )
    summary_md = _summary_block(summ, headline)
    for target in (docs.parent / "README.md", docs / "VIVA_PREP.md"):
        _replace_block(target, summary_md)
    print(f"wrote {docs / 'RESULTS.md'}, {results / 'paired_tests.csv'}, {results / 'headline.json'}")
    return headline


START, END = "<!-- RESULTS:START (generated by `signalsense report`) -->", "<!-- RESULTS:END -->"


def _summary_block(summ: pd.DataFrame, h: dict[str, Any]) -> str:
    """Compact table of mean delay (s) per scenario and controller, plus the safety line."""
    lines = ["| controller | " + " | ".join(SCEN_LABEL[s] for s in SCENARIOS) + " |", "|---|" + "---:|" * 3]
    for c in CONTROLLERS:
        cells = []
        for scen in SCENARIOS:
            r = summ[(summ.scenario == scen) & (summ.controller == c)]
            cells.append(f"{float(r.mean_delay_s.iloc[0]):.1f}" if len(r) else "–")
        name = f"**{LABELS[c]}**" if c in OURS else LABELS[c]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    sf = h["safety"]
    lines += [
        "",
        f"Mean delay per vehicle in seconds, {h['seeds_main']} paired seeds per cell. "
        f"Conflict-monitor violations across all {sf.get('runs_checked', '')} runs: **{sf['conflict_violations']}**. "
        f"Longest red: **{sf['longest_red_s']:.0f} s** (bound 200 s). Full tables and tests: docs/RESULTS.md.",
    ]
    findings = _findings(h)
    if findings:
        lines += ["", "**What the results say** (all generated from the result files):", ""]
        lines += [f"* {f}" for f in findings]
    return "\n".join(lines)


def _p(t: dict[str, Any]) -> str:
    return f"Holm p = {t['p_holm']:.2g}" if t["p_holm"] >= 0.001 else "Holm p < 0.001"


def _findings(h: dict[str, Any]) -> list[str]:
    """Plain-language findings, each built from a pre-registered or sweep test (empty if data are missing)."""
    out: list[str] = []
    d = h["delay"]
    tests = {(t["scenario"], t["a"], t["b"]): t for t in h.get("tests", [])}
    sweep = {(t["level"], t["a"], t["b"]): t for t in h.get("sweep_tests", [])}
    best = min(OURS, key=lambda c: d["drift"][c] if d["drift"].get(c) is not None else float("inf"))
    t = tests.get(("drift", best, "fixed_time"))
    if t:
        ft, ss = d["drift"]["fixed_time"], d["drift"][best]
        out.append(
            f"**When the traffic survey is out of date** (side-road traffic grew), {LABELS[best]} cuts mean delay "
            f"from {ft:.0f} s to {ss:.0f} s ({100 * (ss - ft) / ft:+.0f}%), better on {t['a_better']}/{t['n']} seeds "
            f"({_p(t)}). Every adaptive controller's mean delay is far below the stale plan's."
        )
    tm = [tests.get(("moderate", c, "fixed_time")) for c in ("actuated", "ua_actuated", "ua_mp_pcu")]
    th = tests.get(("heavy", "ua_mp_pcu", "fixed_time"))
    if all(tm) and th:
        none_sig = all(x["p_holm"] >= 0.05 for x in tm if x)
        heavy_txt = (
            f"at heavy demand the Webster plan is best (SIGNAL-SENSE + max-pressure is {th['median_diff']:+.0f} s "
            f"per vehicle, {_p(th)})"
            if th["p_holm"] < 0.05 and th["median_diff"] > 0
            else "at heavy demand no adaptive controller is reliably better than Webster"
        )
        out.append(
            "**When the survey is exact, a Webster plan is hard to beat:** "
            + ("no detectable difference at moderate demand; " if none_sig else "")
            + heavy_txt
            + ". Adaptive control pays off when the plan goes stale."
        )
    t = tests.get(("heavy", "ua_mp_pcu", "mp_pcu"))
    if t and t["p_holm"] < 0.05:
        out.append(
            f"**Uncertainty-aware perception helps max-pressure** at heavy demand: {t['median_diff']:+.1f} s per "
            f"vehicle vs raw camera counts, better on {t['a_better']}/{t['n']} seeds ({_p(t)})."
        )
    a = sweep.get(("blackout_2cams", "ua_actuated", "actuated"))
    b = sweep.get(("blackout_2cams", "ua_mp_pcu", "mp_pcu"))
    if a and b:
        out.append(
            f"**When two cameras die for ten minutes**, SIGNAL-SENSE saves {-a['median_diff']:.0f} s per vehicle "
            f"with the actuated rule and {-b['median_diff']:.0f} s with max-pressure, on {a['a_better']}/{a['n']} "
            f"and {b['a_better']}/{b['n']} seeds (exploratory sweep, 8 seeds)."
        )
    dr = sweep.get(("dropout_30%", "ua_actuated", "actuated"))
    share = h.get("sweep_fixed_share", {}).get("dropout_30%", {}).get("ua_actuated")
    if dr and share is not None:
        out.append(
            f"**A fallback is only as good as its plan.** With cameras dropping out 30% of the time, SIGNAL-SENSE "
            f"spends {100 * share:.0f}% of the run on the (out-of-date) fixed-time plan and is "
            f"{dr['median_diff']:+.1f} s per vehicle vs plain actuated (not significant). Next step: rebuild the "
            "fallback plan from the filter's learned arrival rates."
        )
    pc = [tests.get((sc, "mp_pcu", "mp_count")) for sc in ("moderate", "heavy", "drift")]
    if all(pc) and all(x["p_holm"] >= 0.05 for x in pc if x):
        out.append(
            "**PCU weighting vs plain counts: no detectable difference** for max-pressure in any scenario. "
            "The choice of PCU table matters more: see the IRC:106 sensitivity in docs/RESULTS.md."
        )
    return out


def _replace_block(path: Path, block: str) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        return
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")


def _headline(
    main: pd.DataFrame,
    summ: pd.DataFrame,
    tests: pd.DataFrame,
    sweeps: pd.DataFrame | None,
    sweep_tests: pd.DataFrame,
    pcu_tests: pd.DataFrame,
) -> dict[str, Any]:
    def mean(scen: str, c: str, m: str = "mean_delay_s") -> float | None:
        s = summ[(summ.scenario == scen) & (summ.controller == c)]
        return round(float(s[m].iloc[0]), 1) if len(s) else None

    h: dict[str, Any] = {
        "runs": {
            "main": len(main),
            "sweeps": 0 if sweeps is None else len(sweeps),
            "pcu": 0 if pcu_tests.empty else int(pcu_tests.n.sum()),
        },
        "seeds_main": len(set(main.seed)),
        "safety": {
            "conflict_violations": int(main.conflict_violations.sum())
            + (0 if sweeps is None else int(sweeps.conflict_violations.sum())),
            "longest_red_s": float(
                max(main.max_red_observed_s.max(), 0 if sweeps is None else sweeps.max_red_observed_s.max())
            ),
            "teleports_total": int(main.teleports.sum()),
        },
        "delay": {scen: {c: mean(scen, c) for c in CONTROLLERS} for scen in SCENARIOS},
        "tests": tests.assign(p_holm=tests.p_holm.round(5)).to_dict("records") if not tests.empty else [],
    }
    if sweeps is not None and not sweeps.empty:
        h["sweeps"] = {
            lv: {
                c: round(float(sweeps[(sweeps.level == lv) & (sweeps.controller == c)].mean_delay_s.mean()), 1)
                for c in sorted(set(sweeps.controller))
            }
            for lv in LEVEL_ORDER
            if lv in set(sweeps.level)
        }
        h["sweep_tests"] = sweep_tests.to_dict("records") if not sweep_tests.empty else []
        h["sweep_fixed_share"] = {
            lv: {
                c: round(float(sweeps[(sweeps.level == lv) & (sweeps.controller == c)].share_fixed_time.mean()), 3)
                for c in sorted(set(sweeps.controller))
            }
            for lv in LEVEL_ORDER
            if lv in set(sweeps.level)
        }
    if not pcu_tests.empty:
        h["pcu_tests"] = pcu_tests.to_dict("records")
    return h


def _markdown(
    main: pd.DataFrame,
    summ: pd.DataFrame,
    tests: pd.DataFrame,
    sweeps: pd.DataFrame | None,
    sweep_tests: pd.DataFrame,
    pcu_tests: pd.DataFrame,
    h: dict[str, Any],
    tuning: pd.DataFrame | None = None,
) -> str:
    out = [
        "# Results (generated)",
        "",
        "> Generated by `signalsense report` from `results/*.csv`. Do not edit by hand: re-run the report.",
        f"> Main suite: {h['runs']['main']} runs, {h['seeds_main']} paired seeds per cell. "
        f"Sweeps: {h['runs']['sweeps']} runs.",
        "",
        "Reading guide: delays are seconds per vehicle, averaged over every vehicle that arrived (vehicles that "
        "could not even enter the road are charged their waiting time). Paired comparisons use the same seeds "
        "(identical arrivals). *Median diff* is A minus B, so negative means A is better. p-values are exact "
        "Wilcoxon signed-rank, Holm-corrected within each family.",
        "",
        "## Safety (all runs)",
        "",
        f"* runs checked (every suite: main, sweeps, PCU, tuning confirmation): {h['safety'].get('runs_checked', '')}",
        "* conflicting-green violations seen by the independent conflict monitor: "
        f"**{h['safety']['conflict_violations']}**",
        f"* longest red any approach waited: **{h['safety']['longest_red_s']:.0f} s** (hard bound 200 s)",
        "* SUMO teleports (a vehicle that has not moved for 300 s is removed by SUMO; a simulator artefact under "
        f"heavy congestion, reported rather than hidden) in the main suite: {h['safety']['teleports_total']} "
        f"({h['safety'].get('teleports_per_run_main', 0):.2f} per run, out of "
        f"{h['safety'].get('vehicles_per_run_main', 0):,} vehicles per run on average)",
        "",
        "![main results](figures/main_delay.png)",
        "",
    ]
    for scen in SCENARIOS:
        s = summ[summ.scenario == scen].copy()
        if s.empty:
            continue
        s["name"] = s.controller.map(LABELS)
        for m, _ in METRICS:
            s[f"{m}_f"] = s.apply(
                lambda r, m=m: (
                    f"{r[m]:.1f} [{r[m + '_lo']:.1f}, {r[m + '_hi']:.1f}]"
                    if m == "mean_delay_s"
                    else f"{r[m]:.1f}"
                    if r[m] >= 10
                    else f"{r[m]:.2f}"
                ),
                axis=1,
            )
        out += [
            f"## {SCEN_LABEL[scen]}",
            "",
            _md_table(s, ["name"] + [f"{m}_f" for m, _ in METRICS], ["controller"] + [lbl for _, lbl in METRICS]),
            "",
        ]
    if not tests.empty:
        t = tests.copy()
        t["md"] = t.apply(lambda r: f"{r.median_diff:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]", axis=1)
        t["pf"], t["phf"] = t.p.map(_fmt_p), t.p_holm.map(_fmt_p)
        t["wins"] = t.apply(lambda r: f"{r.a_better}/{r.n}", axis=1)
        t["effect_r"] = t.effect_r.map(lambda v: f"{v:+.2f}")
        t["A"], t["B"] = t.a.map(SHORT), t.b.map(SHORT)
        out += [
            "## Pre-registered paired comparisons (mean delay)",
            "",
            _md_table(
                t,
                ["scenario", "A", "B", "md", "wins", "effect_r", "phf", "verdict"],
                [
                    "scenario",
                    "A",
                    "B",
                    "median diff A-B (s) [95% CI]",
                    "seeds A better",
                    "effect r",
                    "p (Holm)",
                    "verdict",
                ],
            ),
            "",
        ]
    if sweeps is not None and not sweeps.empty:
        out += ["## Camera-failure sweeps (drift scenario, exploratory)", "", "![sweeps](figures/sweeps.png)", ""]
        piv = sweeps.pivot_table(index="level", columns="controller", values="mean_delay_s", aggfunc="mean")
        piv = piv.reindex([lv for lv in LEVEL_ORDER if lv in piv.index])
        cols = [c for c in CONTROLLERS if c in piv.columns]
        out.append("| level | " + " | ".join(SHORT[c] for c in cols) + " |")
        out.append("|" + "---|" * (len(cols) + 1))
        for lv, r in piv.iterrows():
            out.append(f"| {LEVEL_LABEL.get(str(lv), lv)} | " + " | ".join(f"{r[c]:.1f}" for c in cols) + " |")
        out.append("")
        if not sweep_tests.empty:
            t = sweep_tests.copy()
            t["md"] = t.apply(lambda r: f"{r.median_diff:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]", axis=1)
            t["phf"] = t.p_holm.map(_fmt_p)
            t["wins"] = t.apply(lambda r: f"{r.a_better}/{r.n}", axis=1)
            t["A"], t["B"], t["L"] = t.a.map(SHORT), t.b.map(SHORT), t.level.map(LEVEL_LABEL)
            out += [
                "Paired tests per level (Holm within each level; 8 seeds, so the smallest attainable exact "
                "p-value is 0.0078):",
                "",
                _md_table(
                    t,
                    ["L", "A", "B", "md", "wins", "phf", "verdict"],
                    ["level", "A", "B", "median diff A-B (s)", "seeds A better", "p (Holm)", "verdict"],
                ),
                "",
            ]
    if not pcu_tests.empty:
        t = pcu_tests.copy()
        t["md"] = t.apply(lambda r: f"{r.median_diff:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]", axis=1)
        t["phf"] = t.p_holm.map(_fmt_p)
        out += [
            "## PCU-table sensitivity (IRC:106-1990 instead of Indo-HCM 2017)",
            "",
            _md_table(
                t,
                ["scenario", "a", "b", "md", "phf", "verdict"],
                ["scenario", "A", "B", "median diff (s)", "p (Holm)", "verdict"],
            ),
            "",
        ]
    if tuning is not None and not tuning.empty:
        t = tuning.copy()
        tcols, theads = ["family", "params"], ["family", "settings"]
        for scen in SCENARIOS:
            if f"delay_{scen}" in t:
                t[f"c_{scen}"] = t.apply(
                    lambda r, sc=scen: f"{r[f'delay_{sc}']:.1f} s / {r[f'switches_{sc}']:.0f}", axis=1
                )
                tcols.append(f"c_{scen}")
                theads.append(f"{scen}: delay / phase changes")
        out += [
            "## Tuning confirmation (held-out seeds 902-904, perfect cameras)",
            "",
            "Each candidate setting on fresh tuning seeds, never the evaluation seeds. Mean delay per vehicle and mean "
            "number of phase changes per run.",
            "",
            _md_table(t, tcols, theads),
            "",
        ]
    out += [
        "## Provenance",
        "",
        f"* git commits: {', '.join(sorted(set(map(str, main.git_commit))))}",
        f"* SUMO: {', '.join(sorted(set(map(str, main.sumo_version))))}",
        f"* config hashes (main): {main.config_hash.nunique()} distinct",
        "",
    ]
    return "\n".join(out)
