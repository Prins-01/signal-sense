#!/usr/bin/env bash
# SIGNAL-SENSE one-command launcher (Replit "Run" button, or `bash run.sh` locally).
#
#   bash run.sh               install dependencies if needed, check the calibration, start the live dashboard
#   bash run.sh test          lint (ruff), type-check (mypy) and run every test
#   bash run.sh experiments   run every experiment suite (resumable) and regenerate docs/RESULTS.md
#   bash run.sh report        regenerate docs/RESULTS.md, figures and results/headline.json from results/*.csv
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PORT="${PORT:-8000}"

if command -v uv >/dev/null 2>&1; then
  uv sync --extra dev --quiet
  RUN=(uv run --no-sync)
else
  PY="${PYTHON:-python3}"
  if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  if ! python -c "import signalsense, libsumo, fastapi" >/dev/null 2>&1; then
    echo "[signal-sense] installing dependencies (first run takes about a minute) ..."
    python -m pip install -q --upgrade pip
    python -m pip install -q -e ".[dev]"
  fi
  RUN=()
fi

calibrate_if_needed() {
  if ! "${RUN[@]}" python -c "from signalsense.config import RunConfig; from signalsense.sim.calibrate import load_calibration; load_calibration(RunConfig().junction)" >/dev/null 2>&1; then
    echo "[signal-sense] measuring the junction's saturation flow in SUMO (about a minute) ..."
    "${RUN[@]}" python -m signalsense calibrate
  fi
}

case "${1:-dashboard}" in
  dashboard)
    calibrate_if_needed
    echo "[signal-sense] dashboard on http://localhost:${PORT}"
    exec "${RUN[@]}" python -m signalsense dashboard --port "${PORT}"
    ;;
  test)
    "${RUN[@]}" ruff check src tests scripts
    "${RUN[@]}" ruff format --check src tests scripts
    "${RUN[@]}" mypy
    "${RUN[@]}" python -m pytest
    ;;
  experiments)
    calibrate_if_needed
    "${RUN[@]}" python -m signalsense experiments --suite main
    "${RUN[@]}" python -m signalsense experiments --suite sweeps
    "${RUN[@]}" python -m signalsense experiments --suite pcu
    "${RUN[@]}" python -m signalsense report
    ;;
  report)
    "${RUN[@]}" python -m signalsense report
    ;;
  *)
    echo "usage: bash run.sh [dashboard|test|experiments|report]" >&2
    exit 2
    ;;
esac
