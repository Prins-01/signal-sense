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
from typing import Any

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
        for y, c in enumerate(order):
            if c not in s.index:
                continue
            m = float(s.loc[c, "mean_delay_s"])
            lo, hi = float(s.loc[c, "mean_delay_s_lo"]), float(s.loc[c, "mean_delay_s_hi"])
            col = BLUE if c in OURS else GREY
            ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
            ax.plot(m, y, "o", color=col, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(hi + 2, y, f"{m:.0f}", va="center", fontsize=8.5, color=INK)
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
    pd.concat(all_tests, ignore_index=True).to_csv(results / "paired_tests.csv", index=False, float_format="%.5g")
    fig_main(summ, figs / "main_delay.png")
    headline = _headline(main, summ, tests, sweeps, sweep_tests, pcu_tests)
    (results / "headline.json").write_text(json.dumps(headline, indent=2), encoding="utf-8")
    headline["_results_dir"] = str(results)
    (docs / "RESULTS.md").write_text(
        _markdown(main, summ, tests, sweeps, sweep_tests, pcu_tests, headline), encoding="utf-8"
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
        f"Conflict-monitor violations across all runs: **{sf['conflict_violations']}**. "
        f"Longest red: **{sf['longest_red_s']:.0f} s** (bound 200 s). Full tables and tests: docs/RESULTS.md.",
    ]
    return "\n".join(lines)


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
        "* conflicting-green violations seen by the independent conflict monitor: "
        f"**{h['safety']['conflict_violations']}**",
        f"* longest red any approach waited: **{h['safety']['longest_red_s']:.0f} s** (hard bound 200 s)",
        f"* SUMO teleports (vehicles stuck 300 s, removed by SUMO) in the main suite: {h['safety']['teleports_total']}",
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
    out += [
        "## Provenance",
        "",
        f"* git commits: {', '.join(sorted(set(map(str, main.git_commit))))}",
        f"* SUMO: {', '.join(sorted(set(map(str, main.sumo_version))))}",
        f"* config hashes (main): {main.config_hash.nunique()} distinct",
        "",
    ]
    return "\n".join(out)
