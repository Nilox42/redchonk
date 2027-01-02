#!/bin/bash
# Starts RedChonk: ./start.sh [serve|chat|bench|check|same|...] [options]. Without anything: the server, on http://127.0.0.1:8082/v1.
# ROCm and the model are looked for where setup.sh puts them. Elsewhere: REDCHONK_ROCM=/opt/rocm REDCHONK_MODEL=/path/to/model.gguf ./start.sh
here=$(dirname "$(readlink -f "$0")")
if [ -z "$REDCHONK_ROCM" ]; then [ -d "$here/rocm/lib" ] && REDCHONK_ROCM=$here/rocm || REDCHONK_ROCM=/opt/rocm; fi
export REDCHONK_ROCM LD_LIBRARY_PATH=$REDCHONK_ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export REDCHONK_MODEL=${REDCHONK_MODEL:-$here/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}
# ROCm must not page-lock memory by itself: the experts in RAM are tens of GiB, and the system could never move or give back any of it
export HSA_USERPTR_FOR_PAGED_MEM=0 GPU_PINNED_MIN_XFER_SIZE=1048576
program=$here/target/release/redchonk; [ -x "$program" ] || program=$here/redchonk # built here, or finished from the archive of a release
[ -x "$program" ] || { echo "RedChonk is not built yet: run ./setup.sh first" >&2; exit 1; }
[ $# = 0 ] && set -- serve
exec "$program" "$@"
