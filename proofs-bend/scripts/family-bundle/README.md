# Tetris Atlas seven-bag witness

This archive contains an exhaustively replayed online strategy for the 10×20
hard-drop game. All orders of each seven-piece bag are allowed. The player
sees the current piece and may track the remaining bag. There is no hold or
preview. Lines clear before loss is tested.

**Formal status** — Bend's kernel checked entry from the empty board and the
implication from a successful return to infinite play and zero first-loss
counts. The concrete return premise remains open in the kernel. The Rust and
native Bend programs checked it computationally. Formal correspondence with
the Rust engine also remains open.

## Inspect the archive

The ZIP contains one directory, `tetris-atlas-7bag-v1/`. Its `manifest.json`
lists the rule set, source revision, verification status and 47 chunks.
Each chunk has a root list and an independently readable binary stream.
`SHA256SUMS` covers every other file. Compare the ZIP's SHA-256 with a
trusted external digest before executing the supplied code. The internal
checksums detect accidental damage. They do not authenticate a publisher.

From the extracted directory on macOS, using an extractor that preserves
Unix permissions such as `tar -xf`, run the following.

```sh
shasum -a 256 -c SHA256SUMS
cd proofs-bend
dir=../artifacts/certificate/run
entry=../artifacts/certificate/entry-zero
python3 -I -B "$entry/audit-export.py" "$entry/Boundary.bend" "$dir/family.txt"
```

The last command compares the diagram's admitted paths, including reflections,
with the 4,628,646 rows of the text family. Expect `missing=0 extra=0`.

## Rebuild and verify

Use a recent Python 3, Git, Make, a C compiler, Rustup with the toolchain
in `rust-toolchain.toml`, and the exact Bun version in `proofs-bend/toolchain.env`.
Bootstrap fetches the pinned Bend compiler. Cargo may fetch locked dependencies.
The ZIP contains source and data. It excludes installed toolchains and binaries.

Continue in the same shell in `proofs-bend/`. Stop on any failed command.
The full checks can take hours. No strategy search is required.

```sh
export BUN_JSC_numberOfGCMarkers=1
make bootstrap
scripts/family-certificate.sh build "$dir"
"$dir/replay" "$dir/family.txt" "$entry/empty.txt" "$entry/empty.bin"
"$dir/bend-stream" "$dir/family.txt" "$entry/empty.txt" "$entry/empty.bin" +RTS --threads 1 --gpu off
scripts/family-certificate.sh controls "$dir"
scripts/family-certificate.sh check "$dir"
cmp "$dir/logs/full.rust" ../evidence/run/logs/full.rust
cmp "$dir/logs/full.bend" ../evidence/run/logs/full.bend
make verify-family-certificate
./scripts/bend "$entry/Closure.bend" --verdict
```

Require `FAMILY_CONTROLS_OK`, `RUST_FULL_OK`, `BEND_FULL_OK` and 47 matching
replay receipts. The 6,119,978,143 moves count the original edges. Rust also
checks their reflections. Individual chunks alone cannot prove coverage.
`evidence/` preserves the original receipts separately from new outputs.
The final two commands check the general implications, move catalog and
literal opening with the conditional theorems. An `ALL PROOFS CHECK` verdict
for `Closure.bend` leaves its explicit `refute` parameter to be supplied.

## Read the strategy

In `artifacts/certificate/run/`, `family.txt` lists ten decimal column masks
per line with bit zero at the floor. Only bag boundaries have solid columns
of height at most six. Intermediate positions use all 20 rows. The 2,314,655
starts in `representatives.txt` cover the family up to reflection, with 664
self-mirrors. Reflection swaps J with L and S with Z. Match starts by board,
since record order within a stream can differ from its root list.

Each stream has little-endian records with the following layout.

| Tag | Fields after the one-byte ASCII tag |
| --- | --- |
| `R` | 10 × u32 column masks, u64 payload length, then that many move bytes |
| `Z` | u64 number of records, then end of file |

Start a fresh memo table at each root. Refill an exhausted bag before drawing.
For each legal reveal in I J L O S T Z order, read one move and recursively
visit its descendants before the next sibling. Each move encodes the distinct
bottom-first 4×4 footprint's numeric rank in the high nibble and the column
in the low nibble. Reuse a completed subgame only for an exact match of board,
remaining bag and depth. At seven placements the resulting board must belong
to the full family. This is a branching policy, with no future draws exposed.

See [the replay reference](proofs-bend/REFERENCE.md#verifying-the-seven-piece-family)
and [the remaining premise](artifacts/certificate/entry-zero/Closure.bend).
The literal diagram and the stream headers can choose opposite representatives
of a mirror pair. Compare their full sets after reflection.
