#!/usr/bin/env bash
# Apply the CoBAS changes in a new checkout, leaving the input tree untouched.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_CLONE="${UPSTREAM_CLONE:-$ROOT/build/upstream}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/sim}"
GO_BIN="${GO_BIN:-go}"
REV=8f3d6417353c5083c6d56617f255fadd8dc306bc
export GOTOOLCHAIN="${GOTOOLCHAIN:-go1.20.4}"
"$GO_BIN" version | grep -q 'go1\.20\.4 ' || { echo 'Use Go 1.20.4.' >&2; exit 2; }
# Go 1.20 can embed module sums from the local cache even in vendor mode.
# Resolve the toolchain first, then compile with a new empty module cache.
GO_BIN="$("$GO_BIN" env GOROOT)/bin/go"
if [[ -e "$BUILD_DIR" || -L "$BUILD_DIR" ]]; then
  echo "Choose an unused BUILD_DIR. Refusing to replace $BUILD_DIR" >&2
  exit 1
fi
if [[ "$(git -C "$UPSTREAM_CLONE" rev-parse HEAD)" != "$REV" ]]; then
  echo "Expected upstream commit $REV" >&2
  exit 1
fi
mkdir -p "$(dirname "$BUILD_DIR")"
git clone --no-local --no-checkout --quiet "$UPSTREAM_CLONE" "$BUILD_DIR"
cd "$BUILD_DIR"
git checkout --quiet --detach "$REV"
for p in "$ROOT"/go/patches/*.patch; do
  git apply --check "$p"
  git apply "$p"
done
cp -R "$ROOT/go/fgd-overlay/." .
mkdir -p bin
export GOMODCACHE="$PWD/bin/isolated-modules"
mkdir "$GOMODCACHE"
export CGO_ENABLED=0 GOOS=linux GOARCH=amd64
for target in simon cobas-scoredump; do
  pkg=./cmd
  if [[ "$target" != simon ]]; then pkg=./cmd/cobas-scoredump; fi
  "$GO_BIN" build -mod=vendor -trimpath -ldflags="-s -w -buildid=" -o "bin/$target" "$pkg"
  sha256sum "bin/$target" | awk '{print $1}' > "bin/$target.sha256"
  echo "Built bin/$target"
done

PYTHONPATH="$ROOT/src/multitrace/fgd" python3 -c 'from pathlib import Path; from run_e4x import check_binary; check_binary(Path.cwd())'
echo "Verified the frozen simon binary."
