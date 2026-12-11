"""Build the presentation site (site/index.html) from results/headline.json: no number on it is typed by hand.

python -m signalsense report          # writes results/headline.json
python scripts/build_site.py          # writes site/index.html and site/signal-sense-offline.html
                                      # (site/replay.json comes from record_replay.py)
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHORT = {
    "fixed_time": "Webster",
    "actuated": "Actuated",
    "ua_actuated": "SS-Actuated",
    "mp_count": "MP count",
    "mp_pcu": "MP PCU",
    "mp_pcu_fallback": "MP + fallback",
    "ua_mp_pcu": "SS-MP",
}
OURS = {"ua_actuated", "ua_mp_pcu"}
SCEN = {
    "moderate": ("Survey up to date", "moderate demand"),
    "heavy": ("Survey up to date", "heavy demand"),
    "drift": ("Survey out of date", "side-road traffic grew"),
}


def count_tests() -> int:
    """Number of tests pytest collects (per-file counts are summed; pyproject already adds -q)."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:warnings"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    total = 0
    for line in out.splitlines():
        name, _, n = line.rpartition(": ")
        if name.startswith("tests/") and n.strip().isdigit():
            total += int(n)
        elif "tests collected" in line or "test collected" in line:
            return int(line.split()[0])
    return total


def pct(a: float, b: float) -> str:
    return f"{100 * (a - b) / b:+.0f}%"


def build(h: dict[str, Any], cal: dict[str, Any], n_tests: int) -> dict[str, Any]:
    d = h["delay"]
    runs = h["runs"].get("total", h["runs"]["main"] + h["runs"]["sweeps"] + h["runs"].get("pcu", 0))
    k = {
        "drift_ft": f"{d['drift']['fixed_time']:.0f} s",
        "moderate_ft": f"{d['moderate']['fixed_time']:.0f} s",
        "sat": f"{cal['saturation_pcu_h']:,.0f}",
        "rrl": f"{cal['rrl_525W_pcu_h']:,.0f}",
        "conflicts_big": "Zero" if h["safety"]["conflict_violations"] == 0 else str(h["safety"]["conflict_violations"]),
        "runs": f"{runs:,}",
        "tests": str(n_tests),
        "longest_red": f"{h['safety']['longest_red_s']:.0f} s",
        "seeds": str(h["seeds_main"]),
    }
    charts = []
    for scen, (title, note) in SCEN.items():
        rows = [{"label": SHORT[c], "v": v, "ours": c in OURS} for c, v in d[scen].items() if v is not None]
        charts.append({"title": f"{title}: {note}", "note": "mean delay per vehicle, 15 paired seeds", "rows": rows})
    finds = []
    tests = {(t["scenario"], t["a"], t["b"]): t for t in h["tests"]}
    sweep = {(t["level"], t["a"], t["b"]): t for t in h.get("sweep_tests", [])}
    s = h.get("sweeps", {})
    if "blackout_2cams" in s:
        raw, ss = s["blackout_2cams"]["actuated"], s["blackout_2cams"]["ua_actuated"]
        t = sweep.get(("blackout_2cams", "ua_actuated", "actuated"))
        finds.append(
            {
                "big": pct(ss, raw),
                "text": f"delay when two cameras die for ten minutes: SS-Actuated {ss:.0f} s vs "
                f"{raw:.0f} s for the same rule on raw counts ({t['a_better']}/{t['n']} seeds better).",
            }
        )
    best = min(("ua_actuated", "ua_mp_pcu"), key=lambda c: d["drift"][c])
    tb = tests.get(("drift", best, "fixed_time"))
    finds.append(
        {
            "big": pct(d["drift"][best], d["drift"]["fixed_time"]),
            "text": f"delay vs the out-of-date Webster plan ({SHORT[best]}, "
            f"{tb['a_better']}/{tb['n']} seeds better, Holm p = {tb['p_holm']:.2g}).",
        }
    )
    tm = tests.get(("moderate", best, "fixed_time"))
    finds.append(
        {
            "big": pct(d["moderate"][best], d["moderate"]["fixed_time"]),
            "text": "vs Webster when the survey is right: "
            + (
                "no significant difference. An up-to-date plan is hard to beat."
                if tm["p_holm"] >= 0.05
                else f"Holm p = {tm['p_holm']:.2g}."
            ),
        }
    )
    return {
        "k": k,
        "results": {
            "title": h.get("site_title", "Results"),
            "sub": h.get("site_sub", ""),
            "charts": charts,
            "finds": finds,
        },
    }


def main() -> None:
    h = json.loads((ROOT / "results" / "headline.json").read_text(encoding="utf-8"))
    narrative = ROOT / "site" / "narrative.yaml"
    if narrative.exists():
        h.update(yaml.safe_load(narrative.read_text(encoding="utf-8")))
    cal = yaml.safe_load((ROOT / "configs" / "calibration.yaml").read_text(encoding="utf-8"))
    data = build(h, cal, count_tests())
    html = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = html.replace("/*DATA*/null", payload)
    (ROOT / "site" / "index.html").write_text(page, encoding="utf-8")
    # Offline copy: one file with the replay inlined, so it opens by double-click (file://) with no server and no
    # internet. Browsers block fetch() from file:// pages, which is why the hosted page keeps replay.json separate.
    replay = (ROOT / "site" / "replay.json").read_text(encoding="utf-8").strip().replace("</", "<\\/")
    fetch_call = 'fetch("replay.json").then((r) => r.json())'
    if fetch_call not in page:
        raise RuntimeError("template no longer loads replay.json the expected way; update build_site.py")
    offline = page.replace(fetch_call, f"Promise.resolve({replay})")
    (ROOT / "site" / "signal-sense-offline.html").write_text(offline, encoding="utf-8")
    print(json.dumps(data["k"], indent=1))
    print("finds:", *[f["big"] + " " + f["text"] for f in data["results"]["finds"]], sep="\n  ")


if __name__ == "__main__":
    main()
