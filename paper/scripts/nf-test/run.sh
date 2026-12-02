#!/usr/bin/env bash
set -euo pipefail
STUDY_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
export STUDY_ROOT
export PATH="$STUDY_ROOT/.lab/tools/nf-test:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export NXF_HOME="$STUDY_ROOT/.lab/tools/nextflow"
export NXF_VER=25.10.2
export NXF_OFFLINE=true
export NFT_JAVA_ARGS=-Xmx2G
export ASSERTION_PYTHON="$STUDY_ROOT/.lab/envs/nf-test-linux/bin/python"
CONTRACT_OUTPUT="${CONTRACT_OUTPUT:-$STUDY_ROOT/runs/active/fgcs-comparators-20261110/nf-test}"
if [[ "$CONTRACT_OUTPUT" != /* ]]; then
    CONTRACT_OUTPUT="$STUDY_ROOT/$CONTRACT_OUTPUT"
fi
export CONTRACT_OUTPUT
if [[ -f "$CONTRACT_OUTPUT/summary.json" ]]; then
    printf '%s\n' 'Preserve the completed comparison. Prepare a fresh fixture directory and set CONTRACT_OUTPUT to it.' >&2
    exit 2
fi
export CONTRACT_MANIFEST="$CONTRACT_OUTPUT/cases.json"
cd "$STUDY_ROOT/paper/scripts/nf-test"
exec bash "$STUDY_ROOT/.lab/tools/nf-test/0.9.5/nf-test" "$@"
