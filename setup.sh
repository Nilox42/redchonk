#!/bin/bash
# Fetches what RedChonk needs and, from the source code, builds it. Run it again after an error: what is there stays, and a download that broke off goes on.
#   rocm/     AMD's ROCm 10.2: the compiler for the kernels and the HIP runtime. 2.8 GB to load, 11 GB unpacked. Not with REDCHONK_ROCM=/path/to/rocm.
#   models/   the model (53.4 GB), its picture reader (3.4 GB; not with ./setup.sh --no-pictures) and its draft model (1 GB, becomes 0.35 GB)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
HF=https://huggingface.co
MODEL=NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
EYES=mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
DRAFT=NemoChonk-DFlash2-RedHat-Q4_0_Q8cb.gguf
pictures=yes; [ "${1:-}" = --no-pictures ] && pictures=no
finished=no; [ -x redchonk ] && [ ! -e Cargo.toml ] && finished=yes # the archive of a release has the program and no source code
say() { echo "== $*"; }
stop() { echo "setup.sh: $*" >&2; exit 1; }

say "Looking at this PC"
[ "$(uname -sm)" = "Linux x86_64" ] || stop "RedChonk runs on Linux x86-64 only"
grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && grep -qw f16c /proc/cpuinfo || stop "the processor needs AVX2, FMA and F16C"
if [ $finished = yes ]; then
  ./redchonk --version > /dev/null 2>&1 || stop "the finished program does not start here. It needs glibc 2.39 or newer (Debian 13, Ubuntu 24.04). On an older system take the source code: its setup.sh builds the program there"
fi
for t in curl tar sha256sum python3 $([ $finished = yes ] || echo cc); do command -v $t > /dev/null || stop "$t is missing. On Debian or Ubuntu: sudo apt install curl tar coreutils python3 gcc"; done
[ $finished = yes ] || command -v cargo > /dev/null || stop "Rust is missing: see https://rustup.rs, then open a new shell"
python3 -c "import numpy" 2> /dev/null || stop "numpy is missing (it makes the draft model's file). On Debian or Ubuntu: sudo apt install python3-numpy"
[ $pictures = no ] || python3 -I -c "import PIL" 2> /dev/null || stop "Pillow is missing (it opens pictures; needs system python3-pil, not only a virtualenv). On Debian or Ubuntu: sudo apt install python3-pil. Or go without: ./setup.sh --no-pictures"
[ -e /dev/kfd ] || stop "there is no /dev/kfd: the kernel's amdgpu driver does not run, or has no compute part"
[ -r /dev/kfd ] && [ -w /dev/kfd ] || stop "you may not use the card: sudo usermod -aG render,video $USER, then log in again"
ram=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
[ "$ram" -ge 60 ] || echo "   Only $ram GiB of RAM. With one card the experts take about 45 GiB of it, with two about 22."
avail=$(df -BG --output=avail . | awk 'NR==2 {gsub(/G/, ""); print $1}')
[ "${avail:-75}" -ge 75 ] || [ -e "models/$MODEL" ] || echo "   Only $avail GiB free on this drive. ROCm, the model and the build need about 75 GB."

# load URL FILE SHA256: into FILE.part first, so that a file with its final name is always whole
load() {
  [ -e "$2" ] && { echo "   $2 is there"; return; }
  echo "   $2"
  # 22 with a file there: nothing was left to load, because it broke off during the check
  curl -fL --progress-bar -C - --retry 5 --retry-delay 5 -o "$2.part" "$1" || { [ $? = 22 ] && [ -s "$2.part" ]; } || stop "the download broke off. ./setup.sh goes on with it"
  if [ -n "$3" ]; then echo "   checking $2"; echo "$3  $2.part" | sha256sum -c --status || { mv "$2.part" "$2.bad"; stop "$2 does not have the right checksum (kept as $2.bad): run ./setup.sh again. If that happens twice, test your RAM."; }; fi
  mv "$2.part" "$2"
}
# sum REPOSITORY FILE: the SHA-256 that Hugging Face gives for it
sum() { curl -fsS --retry 5 "$HF/api/models/$1/tree/main" | python3 -I -c 'import json, sys; print(next(f["lfs"]["oid"] for f in json.load(sys.stdin) if f["path"] == sys.argv[1]))' "$2"; }
from() { [ -e "$3" ] && { echo "   $3 is there"; return; }; local s; s=$(sum "$1" "$2"); load "$HF/$1/resolve/main/$2" "$3" "$s"; }

say "ROCm"
if [ -n "${REDCHONK_ROCM:-}" ]; then echo "   the one in $REDCHONK_ROCM"
elif [ -x rocm/lib/llvm/bin/clang++ ]; then echo "   rocm/ is there"
else
  load https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx110X-all-10.2.0.tar.gz rocm.tar.gz ""
  rm -rf rocm.new && mkdir rocm.new && tar -xzf rocm.tar.gz -C rocm.new && rm -rf rocm && mv rocm.new rocm && rm rocm.tar.gz
fi

say "The model. It comes from Hugging Face under Mistral's licence: $HF/mistralai/NemoChonk-Nano-95B-A7B-Preview"
mkdir -p models
from ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF $MODEL models/$MODEL
[ $pictures = no ] || from unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-BF16.gguf models/$EYES
if [ -e models/$DRAFT ]; then echo "   models/$DRAFT is there"; else
  R=RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2
  mkdir -p models/draft
  from $R model.safetensors models/draft/model.safetensors
  load $HF/$R/resolve/main/config.json models/draft/config.json ""
  echo "   making models/$DRAFT"
  python3 tools/draft_model.py models/draft models/$DRAFT.part && mv models/$DRAFT.part models/$DRAFT && rm -r models/draft
fi

if [ $finished = no ]; then say "Building"; cargo build --release; fi
say "Done. ./start.sh starts the server, ./start.sh chat talks to the model, ./start.sh check tests the engine on this PC."
