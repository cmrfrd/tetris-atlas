#!/bin/sh
# Build the pinned native Bend search, then start the resource monitor.
set -eu
. "$(dirname -- "$0")/common.sh"

if [ -n "$(git -C "$REPO_DIR" status --porcelain -- proofs-bend)" ]; then
    echo "commit the Bend proof project before an overnight run" >&2
    exit 2
fi

mkdir -p "$REPO_DIR/artifacts"
mode=${3:-fast}
case "$mode" in
    fast) entry=RunReturnSearch; binary="$REPO_DIR/artifacts/return-search" ;;
    diagnostics) entry=RunReturnDiagnostics; binary="$REPO_DIR/artifacts/return-diagnostics" ;;
    *) echo "expected fast or diagnostics" >&2; exit 2 ;;
esac
revision=$(git -C "$REPO_DIR" rev-parse HEAD)
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/$entry.bend" -o "$binary"
exec "$PROJECT_DIR/scripts/watch-return-search.sh" "$binary" "$revision" "${1:-32}" "${2:-4}" "$mode"
