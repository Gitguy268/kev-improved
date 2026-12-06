#!/bin/sh
set -eu
cd "$(dirname "$0")"
[ -d upstream ] || sh fetch-upstream.sh
# Keep the builder setting local to this invocation.
export MODAL_IMAGE_BUILDER_VERSION=2026.10
mkdir -p results
log=$(mktemp "results/modal-launch-XXXXXXXX")
echo "Starting Modal 1.6.4 from $(pwd -P) with image builder $MODAL_IMAGE_BUILDER_VERSION."
echo "Live launch log: $(pwd -P)/$log"
exec /bin/bash -o pipefail -c '
    uv run --no-project --isolated --python 3.13 --with modal==1.6.4 \
        python -u -m modal run --timestamps --detach modal_pilot.py::main 2>&1 | tee "$1"
' kev-launch "$log"
