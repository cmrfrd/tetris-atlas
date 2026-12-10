#!/bin/sh
# Print the digests that pin the infinite-play root: the game and bank
# definitions that Bank.run evaluates, and the exact text of the root claim.
# Compared with frontier.lock by check-frontier.sh.
set -eu
. "$(dirname -- "$0")/common.sh"
cd "$PROJECT_DIR"

# Local imports of one file, as paths relative to the project directory.
imports() {
    dir=$(dirname -- "$1")
    sed -n 's/^import \(\.[^ ]*\).*/\1/p' "$1" | while read -r target; do
        (cd "$dir" && cd "$(dirname -- "$target")" && printf '%s/%s\n' "$(pwd)" "$(basename -- "$target")")
    done | sed "s|^$PROJECT_DIR/||"
}

# Transitive import closure of the file that defines Bank.run.
closure=Tetris/ReturnBank.bend
while :; do
    next=$( { printf '%s\n' $closure; for file in $closure; do imports "$file"; done; } | sort -u)
    [ "$next" = "$closure" ] && break
    closure=$next
done
for file in $closure; do
    printf 'file %s %s\n' "$(shasum -a 256 "$file" | cut -d' ' -f1)" "$file"
done

# The root claim: the InfinitePlay type and the law that states it.
root=$( {
    awk '/^def InfinitePlay\(\) -> Type:/ {on=1} on && /^$/ {exit} on' Proofs/ReturnBranches.bend
    awk '/^law infinite_play_from_empty:/ {print; getline; print; exit}' Proofs/InfinitePlay.bend
} )
if [ "$(printf '%s\n' "$root" | wc -l)" -ne 6 ]; then
    echo "root statement text not found in its expected form" >&2
    exit 1
fi
printf 'root %s infinite_play_from_empty\n' "$(printf '%s\n' "$root" | shasum -a 256 | cut -d' ' -f1)"
