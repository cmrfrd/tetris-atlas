#!/bin/sh
set -eu
. "$(dirname -- "$0")/common.sh"

require_bun
if [ ! -d "$TOOLCHAIN_DIR" ]; then
    mkdir -p "$(dirname -- "$TOOLCHAIN_DIR")"
    git init --quiet "$TOOLCHAIN_DIR"
    git -C "$TOOLCHAIN_DIR" remote add origin "$BEND_REPOSITORY"
    git -C "$TOOLCHAIN_DIR" fetch --depth 1 origin "$BEND_REVISION"
    git -C "$TOOLCHAIN_DIR" checkout --detach "$BEND_REVISION"
fi
require_compiler
actual_version=$("$PROJECT_DIR/scripts/bend" version)
if [ "$actual_version" != "bend $BEND_VERSION" ]; then
    echo "Expected bend $BEND_VERSION, found $actual_version." >&2
    exit 1
fi
echo "Ready: $actual_version, Bun $BUN_VERSION, source $BEND_REVISION"
