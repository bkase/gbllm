#!/usr/bin/env bash
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
rom="${1:-$root/artifacts/builds/gbllm-scifi-champion-b5-split128-e27-interactive.gb}"
sym="${2:-${rom%.gb}.sym}"
out="${3:-$root/.tmp/scifi-champion-b5-e27-acceptance}"
script="$root/scripts/review/scifi-champion-b5-e27-acceptance/interactive-acceptance.js"
materialize="$root/scripts/review/scifi-champion-b5-e27-acceptance/materialize.py"
debugger="$root/target/release/gbf-debug"

if [[ ! -f "$rom" ]]; then
  echo "interactive Sci-Fi Champion b5-split128 E27 ROM not found: $rom" >&2
  exit 2
fi
if [[ ! -f "$sym" ]]; then
  echo "interactive Sci-Fi Champion b5-split128 E27 symbols not found: $sym" >&2
  exit 2
fi

cd "$root"
cargo build --quiet --release -p gbf-debug
mkdir -p "$out"
if [[ "${4:-}" == "--refined" ]]; then
  { echo 'const REFINED_CHAMPION = true;'; cat "$script"; } >"$out/refined.js"
  script="$out/refined.js"
elif [[ "${4:-}" == "--posttrained" ]]; then
  { echo 'const POSTTRAINED_CHAMPION = true;'; cat "$script"; } >"$out/posttrained.js"
  script="$out/posttrained.js"
elif [[ "${4:-}" == "--recall" ]]; then
  { echo 'const RECALL_CHAMPION = true;'; cat "$script"; } >"$out/recall.js"
  script="$out/recall.js"
fi

"$debugger" init \
  --rom "$rom" \
  --sym "$sym" \
  --out "$out/boot.gbsess" \
  --replace-existing-out \
  >"$out/init-envelope.json"

"$debugger" exec \
  --in "$out/boot.gbsess" \
  --script "$script" \
  --out "$out/accepted.gbsess" \
  --timeout 3600 \
  --emit-metrics \
  --replace-existing-out \
  >"$out/exec-envelope.json"

python3 "$materialize" "$out/exec-envelope.json" "$out"
