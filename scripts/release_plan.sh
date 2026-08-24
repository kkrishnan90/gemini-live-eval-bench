#!/usr/bin/env bash
# Local release plan with the same guards the old GitHub pipeline had:
# refuses destructive plans and never persists raw (sensitive) plan JSON.
#
# Inputs:
#   RELEASE_TFVARS   path to release.tfvars.json (default: ../release.tfvars.json)
#   ALLOW_UNAUTHENTICATED   "true"|"false" passed through to terraform
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TF="$ROOT/infra"
TFVARS="${RELEASE_TFVARS:-$ROOT/release.tfvars.json}"
ALLOW_UNAUTHENTICATED="${ALLOW_UNAUTHENTICATED:-false}"

[ -f "$TFVARS" ] || { echo "missing $TFVARS; generate it via release_record.py candidate" >&2; exit 1; }

raw_plan_json="$(mktemp)"
chmod 600 "$raw_plan_json"
trap 'rm -f "$raw_plan_json"' EXIT ERR

terraform -chdir="$TF" init -input=false
terraform -chdir="$TF" plan -input=false \
  -var-file="$TFVARS" \
  -var="allow_unauthenticated=${ALLOW_UNAUTHENTICATED}" \
  -var="orchestrator_min_instances=0" \
  -out=tfplan

# Raw Terraform JSON contains sensitive state values even when marked
# sensitive. Runner-local only; never an artifact nor an input to the
# human-readable evidence below.
terraform -chdir="$TF" show -json tfplan > "$raw_plan_json"

jq '{
  format_version,
  terraform_version,
  summary: {
    create:  ([.resource_changes[] | select(.change.actions == ["create"])] | length),
    update:  ([.resource_changes[] | select(.change.actions == ["update"])] | length),
    delete:  ([.resource_changes[] | select(.change.actions | index("delete"))] | length),
    replace: ([.resource_changes[] | select(
      (.change.actions | index("delete")) and (.change.actions | index("create"))
    )] | length)
  },
  resource_changes: [
    .resource_changes[]
    | select(.change.actions != ["no-op"])
    | {
        address,
        module_address,
        mode,
        type,
        name,
        index,
        actions: .change.actions,
        replace_paths: (.change.replace_paths // []),
        image_refs: ([
          .change.after | .. | objects | .image?
          | select(type == "string" and test("@sha256:[0-9a-f]{64}$"))
        ] | unique)
      }
  ]
}' "$raw_plan_json" > "$ROOT/terraform-plan-evidence.json"

jq -r '
  "Terraform plan evidence (sanitized; raw show output is forbidden)",
  (.resource_changes[]
    | "\(.address)\tactions=\(.actions | tojson)\treplace_paths=\(.replace_paths | tojson)\timage_refs=\(.image_refs | tojson)")
' "$ROOT/terraform-plan-evidence.json" > "$ROOT/terraform-plan.txt"

delete_count="$(jq '[.resource_changes[] | select(.change.actions | index("delete"))] | length' "$raw_plan_json")"
if [ "$delete_count" -ne 0 ]; then
  echo "Terraform plan refused: destroy/replacement actions detected." >&2
  jq -r '.resource_changes[]
    | select(.change.actions | index("delete"))
    | "DESTRUCTIVE: \(.address) actions=\(.change.actions | tojson)"' \
    "$raw_plan_json" >&2
  exit 1
fi

rm -f "$raw_plan_json"
trap - EXIT ERR

echo "Plan OK (no destructive actions). Evidence: terraform-plan.txt"
