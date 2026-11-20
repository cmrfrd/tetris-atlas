#!/bin/sh
# Sourced by scripts in this directory.
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
REPO_DIR=$(CDPATH= cd -- "$PROJECT_DIR/.." && pwd)
TOOLCHAIN_DIR="$REPO_DIR/artifacts/toolchains/bend2"
. "$PROJECT_DIR/toolchain.env"

require_bun() {
    if ! command -v bun >/dev/null 2>&1; then
        echo "Bun $BUN_VERSION is required; install it from https://bun.sh/docs/installation." >&2
        exit 1
    fi
    actual_bun=$(bun --version)
    if [ "$actual_bun" != "$BUN_VERSION" ]; then
        echo "Expected Bun $BUN_VERSION, found $actual_bun (see toolchain.env)." >&2
        exit 1
    fi
}

require_compiler() {
    if [ ! -f "$TOOLCHAIN_DIR/bend2/main.ts" ]; then
        echo "Bend2 is not bootstrapped; run make -C proofs-bend bootstrap." >&2
        exit 1
    fi
    actual_revision=$(git -C "$TOOLCHAIN_DIR" rev-parse HEAD)
    if [ "$actual_revision" != "$BEND_REVISION" ] ||
        [ -n "$(git -C "$TOOLCHAIN_DIR" status --porcelain)" ]; then
        echo "Bend2 checkout must be clean at $BEND_REVISION; inspect $TOOLCHAIN_DIR." >&2
        exit 1
    fi
}
