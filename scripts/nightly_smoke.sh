#!/usr/bin/env bash
# Nightly seeded end-to-end smoke against live Vertex (spec §12.3): one
# scenario, one trial — catches SDK/model drift (changed VAD defaults etc.)
# before it silently shifts scores.
#
# Requires ADC with Vertex access (GOOGLE_CLOUD_PROJECT / _LOCATION honored
# by scripts/run_live_trial.py). Exit 0 only when the trial ends for an
# acceptable reason (goal_resolved | cannot_fulfill).
#
# cron: Cloud Scheduler -> Cloud Run job. Package this script on top of the
# orchestrator image (it has the full workspace) as a Cloud Run job with a
# 02:00 America/Chicago Cloud Scheduler trigger, or run it from any cron box
# with ADC. Post the SMOKE summary line to your alerting channel of choice.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

OUT_DIR="artifacts/nightly/$(date +%F)"
mkdir -p "${OUT_DIR}"

echo "SMOKE start $(date -u +%FT%TZ) out=${OUT_DIR}"

# Bounded: the trial itself caps at 120 s of conversation; the outer timeout
# guards against hangs (connect stalls, brain-call hangs) at 400 s.
set +e
timeout 400 uv run python scripts/run_live_trial.py \
    --max-ms 120000 \
    --out "${OUT_DIR}" \
    | tee "${OUT_DIR}/smoke.log"
status=${PIPESTATUS[0]}
set -e

if [[ ${status} -eq 124 ]]; then
    echo "SMOKE FAIL date=$(date +%F) reason=timeout(400s)"
    exit 1
elif [[ ${status} -ne 0 ]]; then
    echo "SMOKE FAIL date=$(date +%F) reason=exit(${status})"
    exit "${status}"
fi

# run_live_trial.py prints: end_reason=<reason>  task_completion=<...>
end_reason="$(sed -n 's/^end_reason=\([a-z_]*\).*/\1/p' "${OUT_DIR}/smoke.log" | tail -1)"

case "${end_reason}" in
goal_resolved | cannot_fulfill)
    echo "SMOKE OK date=$(date +%F) end_reason=${end_reason} out=${OUT_DIR}"
    ;;
*)
    echo "SMOKE FAIL date=$(date +%F) end_reason=${end_reason:-<missing>} out=${OUT_DIR}"
    echo "  acceptable end reasons: goal_resolved, cannot_fulfill"
    exit 1
    ;;
esac
