# Tetris proofs in Bend2

This project studies infinite safe play from an empty 20×10 board with hard
drop only, no hold, no lookahead and every ordering of every seven-piece bag.
The current Bend library proves game properties and conditional policy
soundness. **It does not yet contain a closed survival policy or guaranteed
entry from empty.** Research is paused.

## Worktree

The project lives in `tetris-proofs-bend` on `feat/tetris-proofs-bend`.
[STATUS.md](STATUS.md) records the current result,
[OBLIGATIONS.md](OBLIGATIONS.md) the missing claims,
[REFERENCE.md](REFERENCE.md) the game and proof interfaces, and
[AGENTS.md](AGENTS.md) the working rules.

```sh
make -C proofs-bend bootstrap
make -C proofs-bend check
make -C proofs-bend test
```

`bootstrap` fetches the pinned Bend2 compiler into ignored `artifacts/toolchains`.
The compiler is written in TypeScript and launched by the pinned Bun runtime;
produced native programs also need the compiler's native backend. The tracked
Tetris implementation and proofs are Bend source. Shell scripts only launch and
bound the compiler checks. There is no project JavaScript, Python, SQLite vendor,
or active search pipeline in this clean slate.

`make check` checks the two Bend entries under 10 CPU / 60 wall seconds each.
`make test` adds two small negative controls. Optional `make verdict` requests
independent kernel checking and needs its separate backend. These checks do not
prove correspondence with [the canonical Rust engine](../crates/tetris-game).

## Source layout

- [Tetris/Game.bend](Tetris/Game.bend) implements `init`, `draw` and `play`.
- `Tetris/` holds game observations and certificate definitions.
- [LAWS.bend](LAWS.bend) states public properties; [PROOF.bend](PROOF.bend)
  supplies their proofs using `Proofs/`.
- `Examples/` holds finite Bend witnesses and the other check entry.

Historical experiments and results remain recoverable from Git history. This
checkout starts future computation work from the Bend proof library.
