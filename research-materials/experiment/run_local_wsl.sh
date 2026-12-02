#!/usr/bin/env bash
# Replay on the existing FGCS-Study-20261120 WSL distribution. Use run_matrix.py on other Linux hosts.
set -euo pipefail
cd "$(dirname "$0")"
study="$(pwd -P)"
runtime="$study/.runtime/workfs"
mkdir -p "$runtime"
if ! mountpoint -q "$runtime"; then
    mount -t tmpfs -o size=1024m,mode=755 tmpfs "$runtime"
fi
mkdir -p "$runtime/nxf/framework/25.10.2"
cp -p /opt/fgcs/nxf/framework/25.10.2/nextflow-25.10.2-one.jar "$runtime/nxf/framework/25.10.2/"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec /opt/fgcs/worker/bin/python -B -u "$study/run_matrix.py" --nextflow /opt/fgcs/nextflow \
    --nxf-home "$runtime/nxf" --runtime "$runtime" "$@"
