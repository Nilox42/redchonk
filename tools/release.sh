#!/bin/bash
# Makes the archive of a release: the finished program, so that its user needs neither Rust nor a compiler. tools/release.sh [FOLDER], else dist/.
# It takes what is committed, without local/, and builds that in a folder of its own. ROCm as for cargo: REDCHONK_ROCM, rocm/ here, /opt/rocm.
set -euo pipefail
here=$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd); cd "$here"
stop() { echo "release.sh: $*" >&2; exit 1; }
[ -z "$(git status --porcelain)" ] || stop "there are changes that are not committed"
if [ -z "${REDCHONK_ROCM:-}" ]; then [ -d rocm ] && REDCHONK_ROCM=$here/rocm || REDCHONK_ROCM=/opt/rocm; fi
export REDCHONK_ROCM
mkdir -p "${1:-dist}"; out=$(cd "${1:-dist}" && pwd)
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
name=redchonk-$version-linux-x86_64
[ ! -e "$out/$name.tar.gz" ] || stop "$out/$name.tar.gz is there already"
work=$(mktemp -d); trap 'rm -rf -- "${work:?}"' EXIT
mkdir "$work/source" "$work/$name"
git archive HEAD -- . ':!local' | tar -x -C "$work/source"
(cd "$work/source" && CARGO_TARGET_DIR=$work/target CARGO_PROFILE_RELEASE_STRIP=symbols cargo build --release --locked)

cd "$work/source"
cp -r --parents README.md LICENSE LICENSE-PYROCLAST-MIT licences docs deploy setup.sh start.sh tools/draft_model.py tools/server_test.py tools/speed.py "$work/$name/"
cp "$work/target/release/redchonk" "$work/$name/"
# the parts of Rust's library that are in the program
rust=$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html
[ -e "$rust" ] || stop "$rust is missing: the licences of Rust's library have to go along"
cp "$rust" "$work/$name/licences/rust-library.html"

cd "$work/$name"
[ "$(./redchonk --version)" = "redchonk $version" ] || stop "the program does not say that it is $version"
for private in "$HOME/" "$here" "$work" "$REDCHONK_ROCM"; do ! grep -rqaF -- "$private" . || stop "the archive names a folder of this PC: $private"; done
glibc=$(grep -aoE 'GLIBC_[0-9.]+' redchonk | sort -Vu | tail -1); glibc=${glibc#GLIBC_}
for f in setup.sh README.md; do grep -qF "glibc $glibc or newer" $f || stop "the program needs glibc $glibc, and $f says something else"; done
chmod -R u=rwX,go=rX .
cd "$work"
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$(git -C "$here" log -1 --format=%ct)" -cf - "$name" | gzip -9n > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256" && cat "$name.tar.gz.sha256")
echo "$(git -C "$here" log -1 --format='%h %s')"
