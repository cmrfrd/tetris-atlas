# Tetris proofs in Bend2

Prove that an online strategy can play forever from an empty 20×10 board using
hard drop only, no hold, no lookahead, and every legal ordering of every 7-bag.
The current library proves game properties and conditional certificate soundness.
**No closed survival policy with guaranteed entry from empty has been established.**
Research is paused; documentation and maintenance do not resume it.

## Read the project

| File | Owns |
| --- | --- |
| [STATUS.md](STATUS.md) | Current result, validation checkpoint and research frontier |
| [OBLIGATIONS.md](OBLIGATIONS.md) | Open claims, dependencies and completion criteria |
| [REFERENCE.md](REFERENCE.md) | Game semantics, proof map, certificate contracts and commands |
| [AGENTS.md](AGENTS.md) | Stable development, verification and reporting rules |
| [HISTORY.md](HISTORY.md) | Settled/rejected routes and recovery of historical reports |
| [EVIDENCE.json](EVIDENCE.json) | Current claim IDs, scoped outcomes and exact receipt identities |

These six Markdown files are the maintained documentation surface. Historical
experiment narratives live in Git, not in parallel progress documents. Large
certificates, databases, generated code and logs remain under ignored
`../artifacts/`; the evidence registry contains references, not those payloads.

## Setup and checks

Use this worktree, `tetris-proofs-bend`, on `feat/tetris-proofs-bend`. This is the
Bend initiative, separate from the Lean worktrees and root Rust project. The
base was Tetris Atlas main at `d3c22f6d`; setup and dependencies are pinned in
[toolchain.env](toolchain.env): Bend 2.0.40 and Bun 1.3.9.

From the repository root, with the pinned Bun available:

```sh
make -C proofs-bend bootstrap
make -C proofs-bend version
make -C proofs-bend guide
make -C proofs-bend check
make -C proofs-bend test
```

Bootstrap fetches the pinned compiler into ignored artifacts; it does not install
Bun or an additional prover. The check wrapper requires `timeout` or `gtimeout`.
`make check` checks every pure source through four entries. `make test` also runs
negative/mutation controls and finite integrations. Optional `make verdict`
requires BendTT or its separate Lean 4.34.0 toolchain; ordinary checking is not a
kernel verdict. See [validation](REFERENCE.md#validation-and-tools).

## Source layout

- [Tetris/Game.bend](Tetris/Game.bend): fixed-column executable core, `init`, `draw`, `play`.
- `Tetris/`: game observations, state/history definitions and executable certificate checkers.
- [LAWS.bend](LAWS.bend): public statements and their assumptions.
- [PROOF.bend](PROOF.bend), `Proofs/`: proof wiring, reusable arguments and their proof-only predicates.
- `Examples/`: finite literal witnesses and controls, including separately checked large entries.
- `research/`, `scripts/`: offline discovery, replay, storage, orchestration and gates.
- `vendor/`: pinned SQLite sources and licensing; foreign effects stay outside proofs.

LAWS and PROOF use matching subject sections and declaration order: game rules,
histories, geometry, online policies, certificates, budgets, inverse transitions
and witnesses. Follow the same named entry between them, then follow its imports.

The canonical Rust engine is [crates/tetris-game](../crates/tetris-game).
Formal correspondence to it remains an open obligation. This library reasons
about the actual Bend game, rather than trusting an unproved second game model.
