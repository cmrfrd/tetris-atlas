# Bend game and proof reference

## Game

The board has 20 playable rows and 10 fixed columns. Only hard drops are legal;
there is no hold or future-piece preview. Each bag contains O, I, S, Z, T, L
and J exactly once, in any order. The player sees the current piece and may
know which pieces remain in the bag.

[Tetris/Game.bend](Tetris/Game.bend) stores ten U32 columns in physical order.
Bits 0–19 are playable cells; higher bits retain overflow until row clearing.
`State` also stores remaining bag membership. `init()` starts empty with a full
bag; `draw(state,piece)` refills an exhausted bag at the next draw, removes the
selected available piece and rejects an absent one; `play(turn,rotation,column)`
returns Invalid, TopOut or Played with the complete successor and line count.
Placement clears rows before testing loss. The canonical Rust engine is
[crates/tetris-game](../crates/tetris-game); a formal correspondence proof is
still required.

## Proofs

[LAWS.bend](LAWS.bend) holds public statements. [PROOF.bend](PROOF.bend) supplies
matching proof bodies and imports reusable arguments from `Proofs/`. Game and
certificate definitions live in `Tetris/`. Finite witnesses live in `Examples/`.
The public library includes geometry, hard-drop contact and descent, clearing,
bag and history invariants, conservation, online policy conditions, finite
return certificates, bounds, inverse transitions and reflection. A conditional
soundness theorem says what an accepted certificate implies; it does not
produce a closed survival family.

The two ordinary check entries are `PROOF.bend` and `Examples/ALL.bend`.
An import can be essential coverage even when it has no qualified call.
Inspect their import closure when adding a pure Bend source.

## Toolchain and checks

[toolchain.env](toolchain.env) pins Bend2 and Bun. `scripts/bend` launches the
pinned external compiler using Bun; `scripts/check.sh` enforces 10 CPU and 60
wall seconds for each proof entry and requires `ALL PROOFS CHECK`. Run `make
check` for both entries or `make test` to add two Bend negative controls.
`make verdict` is the optional independent kernel gate and needs its separate
backend. The small controls do not replace the removed mutation and runtime
integration suites. A missing verdict, cap hit or parser error is unresolved.

Bend's native parallel runtime is intended for future independent search and
certificate work. The current proof checker checks statements; running a
native Bend program in parallel does not itself validate its claimed result.
A future candidate must bind its input and output, prove or check every required
branch, and compare serial and parallel results under the same target and
resource budget. Host shell remains only for bounded tool invocation and the
external compiler. Generated outputs belong in ignored `../artifacts/`.
