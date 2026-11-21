# Reachable pressure-family obligations

This follows `FULL-PRESSURE.md` with a fresh disk-backed queue rooted only at
the accepted empty-board program. It adds twenty-one accepted continuation
programs, reaching twenty-two including the seed. There is no closed safe set
or infinite-play witness. The original solid/smooth worklist is unchanged.

## Admission and resource settings

The private full-game target remains exactly Boundary(17), exhausted bag, and
both fixed five-column halves satisfying cells <=40 and deficit <=48, where
deficit is five times maximum height minus physical cells. No game, piece
assignment, placement or row-clear rule changes. q1's separately accepted
conditional program is not seeded into this queue. Initial obligations come
only from the actual empty-board program's root-reachable endpoint census.

Each key is the exact eleven U32 words (44 bytes), including the bag. The queue
stores every distinct endpoint/duration edge of a selected finite program.
READY means a checked finite return to the proposed target, not a winning or
closed state. NEEDS and UNKNOWN are both open obligations. No producer-negative
exclusions or negative caches are imported.

The first pass schedules four tasks at a time through phases 8,6,4,2,0 twice,
prioritizing high deficit/height within each phase. It runs forty seven-placement
queries with fresh power-sixteen native caches, eight million ticks, eight MiB
emitted bytes and sixty wall seconds per command. SQLite uses an eight MiB page
cache and disk temporary storage. The queue has a 150,000-state admission cap;
a program whose complete frontier exceeds it cannot become READY. This cap is
not reached. These settings bound components/work; no hard pipeline RSS limit
or GPU parallelism is claimed.

## Results and retained checkpoints

The first pass accepts seventeen new programs. All twenty-three remaining
queried cases exhaust exactly eight million ticks and stay UNKNOWN. Its seed
is replayed again before reuse; all eighteen READY components have canonical
compiled Bend acceptance, fresh actual-game pressure replay and complete
disk-backed endpoint extraction/census.

A separate resume copies the first checkpoint and selects two unresolved roots
per phase, prioritizing lower height. Ten fresh-cache retries use sixty-four
million ticks with the same target, seven-placement duration and other caps.
Six exhaust that budget. Four produce WIN reports; a relocated replay-wrapper
import fails before pressure checking, so none is initially promoted. Those
four saved reports are subsequently replayed and installed without rerunning
their searches, in another separately preserved checkpoint.

| Checkpoint | READY | NEEDS | UNKNOWN | Exact edges |
|---|---:|---:|---:|---:|
| First pass | 18 | 11,955 | 23 | 12,059 |
| Recovered 64m resume | 22 | 14,522 | 19 | 14,626 |

The audited pre-repair checkpoint is
`artifacts/full-pressure-worklist/resume-64m-recovered/work.sqlite`, SHA-256
`d1a1c51c2c5cf1924f4989e1e7af256d5ab08eced2f9f8b0b46a253168edb2db`.
It has 14,563 states, 14,541 open obligations and no exclusions. Its database
occupies 5,414,912 bytes. Each original first-pass/resume database is retained;
the first-pass SHA is
`87152f19f95aa48e188504318d9c758464f1853aa9255aea5bb70721638e552d`.

| Cell phase | READY | NEEDS | UNKNOWN |
|---|---:|---:|---:|
| 0 | 2 | 659 | 7 |
| 2 | 2 | 2,986 | 6 |
| 4 | 8 | 3,632 | 0 |
| 6 | 4 | 4,791 | 4 |
| 8 | 6 | 2,454 | 2 |

Only four of the original 1,943 first-bag endpoints have checked continuations
here; the other 1,939 remain NEEDS. Later queries follow deeper newly reachable
states to cover all phases. Therefore these totals do not establish complete
two-bag entry or improve the earlier complete two-bag result under another
target. Every current UNKNOWN root has height 15..17, 66..80 cells and maximum
half-deficit 45..48. This suggests testing parent-policy repairs to avoid those
endpoints, rather than relying only on larger search budgets. It is no losing-
state or pressure-family impossibility result.

## Independent acceptance and queue audit

Each positive requires canonical actual replay, the unchanged compiled pure Bend
bounded graph checker at Boundary(17), and an independent all-row pressure audit.
That audit counts physical cells independently, checks the compiled private
predicate, and binds the actual table/report/acceptance digests. The weaker
canonical Boundary receipt alone cannot promote a pressure result.

`artifacts/full-pressure-worklist/audit.py` independently reconstructs the exact
edge/state union from every READY program's bound census, compares both set
differences against the checkpoint, checks the complete state fields and phase
equations, and checks graph reachability from the actual init key. All twenty-two
components receive fresh actual-game/pressure replay against their canonical
receipts. Counts, pending labels, program pointers and the full
retry ledger agree. Historical UNKNOWN results remain retained after a later
positive; four replay recoveries are distinguished from fifty search queries.
All twenty-nine resource-exhausted results remain UNKNOWN in that history.

Three controls validate the new acceptance/audit boundaries:

- A synthetic, valid canonical Boundary program ends outside pressure. Canonical
  compiled Bend accepts it; the stronger auditor rejects its actual terminal.
  This raw-board control has no new-game reachability claim.
- Removing one complete edge, with updated database digest and summary counts,
  is rejected specifically as a missing edge.
- Removing one pending state with updated digests/counts is rejected specifically
  as a missing state. A checksum mismatch is not the basis of either rejection.

The first resume launch also omitted two top-level aliases while extracting
unchanged controller helpers; it failed before spawning searches. That failed
preparation is retained separately. The relocated-import failure retains all
native reports and checker diagnostics. Its correction uses a working-directory
resolved canonical import and records its own module digest. Neither failure is
a game result or an accepted certificate.

## Gates and remaining work

`make test-native-return` passes again, including native/bounded graph,
serial/parallel/compiled Bend, UNKNOWN, malformed-witness and disk-frontier
controls. The ordinary root suite at `363d45d6` remains applicable: 107 public
laws, 24 examples, 34 core / 59 spec mutants and 22 negatives. No public Bend,
native producer, checker, Rust or dependency source changes in this follow-up.
The root/scoped guides, RULES.md, VARIABLE-FRONTIER.md and NATIVE-RETURN.md were
reviewed; interfaces and required workflows need no edits. Optional BendTT,
external lawcheck/statechart, GPU and root Cargo/merge gates remain unrun.

Exact sources, controls, component receipts, failed attempts and all checkpoints
remain under `artifacts/full-pressure-worklist/`; `manifest.json` binds them.
The original global worklist remains byte-identical at
`afc0f4208d5068a33cc65e94e4bcc24520c12ebdc568a1fe4e4c4767f3b6bc91`.

Next work must address the reachable open obligations and policy choices that
produce them. A final certificate still needs every required response, complete
successor closure, nonempty progress, all bag phases and actual initial entry.
Queue audits and finite READY programs do not establish those missing facts.


The later [parent repair](PARENT-REPAIR.md) replaces the four expanded initial
endpoint programs with checked lower-height/deficit returns and recomputes
reachability in a separate checkpoint. This entire checkpoint remains preserved.
The repairs detach deeper old branches; they do not establish closure or improve
coverage of the other 1,939 initial endpoint obligations.
