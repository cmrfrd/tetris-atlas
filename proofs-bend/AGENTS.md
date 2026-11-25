# Bend2 Tetris proofs: working rules

This is the pure Bend2 initiative on `feat/tetris-proofs-bend` in the primary
`tetris-proofs-bend` worktree. The user authorized work here; parent Lean rules
apply to the separate Lean project. Confirm checkout and preserve unrelated work.
Parent [AGENTS.md](../AGENTS.md) owns shared mission and root merge gates.

## Read first

Read [STATUS.md](STATUS.md), [OBLIGATIONS.md](OBLIGATIONS.md), and the relevant
part of [REFERENCE.md](REFERENCE.md). The exact statements in `LAWS.bend` and
current source/manifests prevail over historical narratives.

For Bend work use `make guide`, `./scripts/bend base`, the pinned
[bend-ldd skill](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/SKILL.md)
and its [proof reference](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/references/proofs.md).
For proof work also read the repository's
[proof-building skill](../.agents/skills/proof-building/SKILL.md).
Resolve syntax against the pinned compiler. Skills do not authorize installation,
publication, goal resumption or changed game semantics. Existing approved variant
choices do not need repeated permission.

## Goal and research discipline

The ultimate goal is a certified online policy that survives every legal bag
sequence from empty. Preserve the distinction between checked theorems,
computational certificates, heuristic hints and unresolved work. The research
goal remains paused until the user resumes it; maintenance is separate.

Before a research batch state one question, exact target/domain, expected effect
on closure or entry, resource budget, and a stopping/decision criterion. Keep one
primary compute question and only proof work tied to a named dependency. A
finished exclusion parks that route until a stated assumption changes. A retry
needs a reason beyond a previous UNKNOWN. Do not manufacture new auxiliary laws
or tooling solely to keep activity going.

Batch independent inspections/commands and inspect combined output. Keep edits,
checks and commits sequential. Use focused independently checkable commits.
Report outcome and evidence, not a running list of commands or nominal order counts.

## Execution direction

For new large research computations, put game transitions, search decisions,
pruning and certificate acceptance logic in Bend. Compile and run native Bend;
partition independent work with Bend's parallel calls when their costs are
reasonably balanced. Measure one thread against multiple threads on the same
bounded workload, with identical decisions and accepted certificates. Try GPU
execution only on work that suits it and retain it only after a measured gain.

Use host scripts for launching bounded jobs, file and database effects, format
conversion and digest-bound receipts. Existing Bun/Python searches and audits
remain historical evidence; migrate an active path by checking equivalence on
the same frozen inputs before replacing it. A host computation does not become
a Bend proof merely because it calls the Bend game. Keep the independent
certificate check and its soundness argument separate from the producer. The
ordinary Bend proof checker validates laws; parallel native execution does not
replace that gate. Research remains paused until the user resumes it.

## Documentation ownership

Maintain exactly the six top-level Markdown guides linked from README. Do not
create a report per experiment or duplicate progress into several files.

- README: setup/navigation; STATUS: current frontier and validation.
- OBLIGATIONS: open claims/dependencies; REFERENCE: stable interfaces/workflows.
- HISTORY: brief settled/rejected conclusions; this file: stable working rules.
- EVIDENCE.json: scoped current claims and receipt identities. Large outputs stay
  ignored under `../artifacts/`. Historical full reports remain recoverable in Git.

Every change updates the relevant owned facts in the same commit. An experiment
updates its registry entry and STATUS only if the frontier changes; logs and
attempt narratives stay in artifacts. Update obligations when a claim changes.
Record failed checks, resource limits and skipped gates. Do not append validation
counts or experiment instructions throughout the other guides. Never describe an
old receipt as a fresh execution. New documentation files require an actual new
responsibility, not a new search attempt.

## Game and proof contracts

Keep 20×10, hard drop only, no hold/preview, 7-bag semantics and the direct
`init`, `draw`, `play` interface. The runtime board has ten fixed U32 columns.
Preserve overflow through clearing, clear before loss, and the canonical J
rotation labels. Keep geometric operations named and separable for proofs.
Policy decisions use current piece, visible board/bag and prior history only;
future draws belong to the environment after the current move.

Keep game definitions, independent observations and executable certificate checkers
in Tetris. Put proof-only predicates beside their arguments in Proofs; keep public
claims in LAWS and discharged wiring in PROOF. Prefer these existing directories
and consolidate shared definitions rather than creating parallel specification
trees. Retain law domains and their negative controls. State the
meaning and purpose above each new law and independently review its quantifiers
and premises against the approved intent. No holes, unsafe recursion, foreign
implementations or floating point in the proof closure. Effects stay in runtime
harnesses. A second model needs a proved bridge to the executable.

Keep LAWS declaration-only: observations and predicates belong with their subject
modules. Maintain matching subject sections and declaration order in LAWS and
PROOF so each public claim has an easy-to-find implementation. Share repeated
arguments in Proofs rather than repeating case splits in the public wiring.

Use the existing structural bit/count arguments and shared abstractions before
adding duplicates. All game/proof sources remain Bend; host orchestration supplies
no proof terms. Profiling compiler copies are diagnostic only; final checks use
the original pin and limits.

## Validation

For relevant game/proof/tooling changes run `make test`, plus affected optional
backend gates in [REFERENCE.md](REFERENCE.md#validation-and-tools). Check focused
claims after each nontrivial edit. For documentation-only changes validate local
links, source references, receipt identities and unchanged executable statements;
check any proof entries whose import/source comments changed. Do not rerun costly
research as a documentation check.

`make check` must exit zero and print the clean verdict under **10 CPU / 60 wall
seconds**. Missing verdicts and resource exhaustion are unresolved. Never raise
limits or weaken statements to pass. Preserve complete source-entry coverage.
Mutation checks need a fresh passing baseline and the expected proof diagnostic;
syntax failures/timeouts do not count. Update selectors when code moves.

`make verdict` is the separate optional BendTT kernel gate. Do not install a new
prover to make it pass. External lawcheck/statechart tools are not bundled;
report their missing/unrun status. Run all parent Rust gates before merging to
root main; isolated work must report skipped gates.

## Certificate and compute discipline

- Keep at most **four actual Game workers total**, including discovery, replay
  and acceptance across overlapping jobs. Component caps/RSS are not aggregate
  memory bounds. Preserve existing backend guards and per-command limits.
- Freeze exact target, board/bag, horizon, duration mode, source and checker
  identities. Fresh target/mode means fresh cache lifetime. Exact and bounded
  horizon results are not interchangeable; zero-step targets cannot stand in for
  progressing recurring roots.
- Accept positives only after complete actual replay, all applicable draws,
  exact successors/leaf membership, canonical compiled Bend checks and relevant
  semantic controls. Recheck a composed root even when its components passed.
- Negatives need complete response coverage for their exact scope. Check all
  forty actions or proved equal-shape representatives. Caps, missing hints,
  absent layers and producer failures remain UNKNOWN. Never reuse a smaller-
  target negative against an enlarged target without a sound checked transfer.
- Bind every inverse partition to its input slice, mask, pressure and child
  identities. Independently verify coverage/joins, preserve accepted ranges,
  and split capped work. A partial upper set must not be described as exact.
- Use exact full-word state equality. Prefilters only reject; possible hits
  still need exact lookup. Validate bounds before compact encoding. Native,
  legacy, SQL and host codecs have distinct contracts and work units.
- Bind every reused table/component and relocate references with strict rank
  descent. Check all stored rows, complete root coverage and exact endpoint
  inclusion. Keep target-specific exclusion facts separate from storage misses.
- Closure requires an option at every retained root whose every endpoint remains
  in the family. Independent catalog pruning is scoped to recorded options.
  M3 additionally requires actual initial membership or guaranteed online entry.

Store immutable receipts, certificates and failed attempts under ignored
artifacts. Keep digest-checked reuse and provenance; do not silently overwrite
accepted evidence. Git preserves the registry, not ignored payloads. Agree on
backup/publication separately before relying on another machine to reproduce them.

Performance changes require representative paired workloads, identical-baseline
controls, equal correctness/certificate checks, raw parameters and rejected
results. Report runtime, source size, compression and memory separately. Neither
fewer calls nor smaller buffers alone establish faster execution or lower RSS.
