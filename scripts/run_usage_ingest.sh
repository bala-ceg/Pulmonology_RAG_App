#!/usr/bin/env bash
# Load tenant usage events from the Azure tenant-usage files into p_usage_event.
#
# Manual:  scripts/run_usage_ingest.sh                     # yesterday (UTC)
#          scripts/run_usage_ingest.sh --date 2026-12-29   # one UTC day
#          scripts/run_usage_ingest.sh --dry-run           # count only, no inserts
# Cron (02:15 UTC daily):
#   15 2 * * * /path/to/Pulmonology_RAG_App/scripts/run_usage_ingest.sh
#
# Output is appended to logs/nightly_usage_ingest.log; exit code 1 if any insert failed.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    for candidate in .venv/bin/python venv/bin/python myenv/bin/python python3; do
        if command -v "$candidate" >/dev/null 2>&1 || [[ -x "$candidate" ]]; then
            PYTHON="$candidate"
            break
        fi
    done
fi

mkdir -p logs
"$PYTHON" scripts/nightly_usage_ingest.py "$@" 2>&1 | tee -a logs/nightly_usage_ingest.log
exit "${PIPESTATUS[0]}"
