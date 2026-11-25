#!/bin/sh
# Build the pinned native Bend search, then start the resource monitor.
set -eu
. "$(dirname -- "$0")/common.sh"

if [ -n "$(git -C "$REPO_DIR" status --porcelain -- proofs-bend)" ]; then
    echo "commit the Bend proof project before an overnight run" >&2
    exit 2
fi

mkdir -p "$REPO_DIR/artifacts"
binary="$REPO_DIR/artifacts/return-search"
revision=$(git -C "$REPO_DIR" rev-parse HEAD)
"$PROJECT_DIR/scripts/bend" "$PROJECT_DIR/RunReturnSearch.bend" -o "$binary"
exec "$PROJECT_DIR/scripts/watch-return-search.sh" "$binary" "$revision" "${1:-32}" "${2:-4}"
