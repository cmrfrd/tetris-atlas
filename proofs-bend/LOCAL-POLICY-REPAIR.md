# Local online policy repair with checked successor continuations

The current uniform height-eight / half-deficit-twenty candidate has 44 checked
finite programs. Six local policy replacements retain all 37 previously checked
program roots, and seven new endpoint continuations also pass verification.
The preceding checkpoint in [BRIDGE-RETURNS.md](BRIDGE-RETURNS.md) remains intact.
Neither checkpoint is a certified closed safe set.

A later [complete two-bag entry](STRICT-TWO-BAG-ENTRY.md) uses a separate initial
policy and checked corpus to enter the same endpoint family. The 44-program
policy and counts below remain preserved; its original initial continuation
coverage is still partial.

## Repair actual responses, preserving the endpoint contract

Read-only incoming-edge inspection shows that the seven previously queried
UNKNOWN boards have six distinct immediate parents, at distances one through
four macrosteps from init. Each UNKNOWN has one represented incoming parent;
one parent generates two of them. The endpoint family is unchanged: exhausted
bag, actual height at most eight, each fixed half at most forty cells and
half-deficit at most twenty. The complete twenty-row Game remains unrestricted
mid-bag, with hard drop, no hold/lookahead and canonical row clearing.

Six fresh full-parent flat-order searches all pass canonical compiled Bend,
strict actual-game replay and endpoint census at depth seven / sixteen million
ticks. They avoid the seven exact boards, but yield larger endpoint sets and
retain none of those parents' previously checked continuation children. These
valid alternatives are retained as unselected evidence.

An initial last-response-only prototype repairs five parents; one I response
has no usable alternative within that local attempt. This is not a game-loss
or impossibility result. The selected tool instead appends repaired DAG nodes
and propagates references toward the root. Five parents need one final-response
change each. The remaining parent needs four response changes, including one
penultimate response and a freshly synthesized one-step child. Small synthesis
covers every legal subsequent draw, with maximum synthesis rank two, 200,000
candidate-placement trials per parent and an 80,000-row output cap. No cap is
exhausted. Actual candidate trials are forty per simple parent and 240 for the
remaining parent, excluding source replay/audit; these units are not native
machine ticks or a total-cost benchmark.

The selected six programs append 68 rows and preserve every original table row
byte-for-byte. Original unused rows may still reach the old UNKNOWN boards;
they remain valid for the unchanged endpoint predicate and must still pass replay.
The requested root's complete reachable endpoint census determines policy
coverage. All new graphs pass unchanged canonical compiled pure Bend checking,
independent strict actual Game replay and complete root-reachable extraction.
Their nine response edits replace exactly seven distinct endpoints without
changing any parent's endpoint count or losing a checked continuation child.

| Parent inventory ordinal | Endpoints before / after | Changed bag orders | Prior checked children retained |
|---|---:|---:|---:|
| 1 | 711 / 711 | 2 | 0 |
| 2 | 589 / 589 | 11 | 1 |
| 3 | 795 / 795 | 7 | 0 |
| 4 | 512 / 512 | 2 | 3 |
| 5 | 562 / 562 | 7 | 3 |
| 6 | 1,093 / 1,093 | 1 | 3 |

Independent paired actual-play enumeration checks all 5,040 next-bag orders
for each parent. Exactly thirty component order histories change across these
six roots; every changed history formerly ended at one of the queried UNKNOWNs.
All other move sequences are preserved. These are component counts, not thirty
full initial-game histories. Moves remain fixed responses to the current piece
and current/history state before the next draw. Knowing the remaining bag is
allowed; the certificate never selects an earlier move using a future draw.

The historical UNKNOWN keys are used to guide policy synthesis, not as excluded
or losing game states. No negative claim follows about them. If a future selected
policy reaches one again, it becomes an open obligation again.

## Check the newly introduced endpoints too

Each of the seven new endpoints receives a fresh seven-placement continuation
query with the same flat-order producer, original endpoint target, power-sixteen
cache, sixteen-million-tick budget and eight MiB emitted cap. Five succeed;
two exhaust the budget and remain UNKNOWN in their original reports. Separate
sixty-four-million-tick retries accept both. All seven positives pass canonical
compiled Bend, strict replay and complete censuses; none reaches an old UNKNOWN
key. Four workers, GPU off and sixty wall seconds per command remain the limits.
No cache changes target during its lifetime.

The seven continuation programs have 1,201 / 1,391 / 1,880 / 1,697 / 1,387 /
1,336 / 1,246 distinct endpoints in new-endpoint inventory order. Six full-parent
alternatives, seven initial continuation probes and two retries are retained as
fifteen native searches. Local synthesis is separate from that count. The two
exhausted results remain recorded as UNKNOWN; later positive retries do not turn
the original searches into negative facts or rewrite their outcomes.

## Current independently reconstructed checkpoint

`artifacts/pressure-feedback/checkpoint/work.sqlite`, SHA-256
`a41f48c9356919e52460680e3a4ced8f4ae1e9fe3738a53ddf2075826b2aff4e`,
contains 43,838 complete states: 44 READY and 43,794 NEEDS, with 44,319 exact
endpoint/duration edges and zero exclusions. Its observed size is 18,112,512
bytes. Every installed program takes seven placements. All 37 previous READY
roots remain represented and READY; six use the checked local replacements.
The seven additions are actual new continuations, not relabelled UNKNOWNs.

| Cell phase | READY | NEEDS |
|---|---:|---:|
| 0 | 9 | 10,282 |
| 2 | 8 | 7,793 |
| 4 | 8 | 7,718 |
| 6 | 8 | 8,984 |
| 8 | 11 | 9,017 |

Fresh independent audit reconstructs the selected program bank from the prior
checkpoint and bound positive records, verifies target/producer identities,
replays every stored row and enumerates every next-bag order at all 44 roots.
Those 221,760 component order replays independently reproduce each exact census
endpoint set. Complete edge and state unions match in both directions; every
represented state is reachable from actual init. Source-prefix/local-history
claims are rechecked for each replacement.

The seven old UNKNOWN keys are absent because the selected policies no longer
reach them, not because queue admission rejects them. The old checkpoint and all
historical results remain unchanged. The new graph has no state currently labelled
UNKNOWN, but its 43,794 NEEDS states are unexpanded obligations. Zero UNKNOWN is
not zero unresolved work or evidence of closure. The selected initial entry still
has four READY / 1,939 NEEDS endpoints; complete initial two-bag coverage remains
missing. The larger frontier reflects newly explored branches, not convergence.

## Controls, gates and remaining scope

A deliberately stale root selects the old policy from the preserved source
prefix. It passes fresh canonical compiled Bend, strict endpoint replay and a
fresh complete census. The repair-specific independent audit nevertheless
rejects it for still reaching a queried UNKNOWN. This separates ordinary target
acceptance from the stronger claimed repair. Fresh copies with an omitted edge,
omitted pending state or forged CLOSED label are also rejected after updating
database digests, counts and phase summaries.

`make test-native-return` passes again. Public Bend game, proof, native and checker
sources remain unchanged; the passing full ordinary suite at `adf107ed` still
applies (108 public laws, 25 examples, 34 core / 62 spec mutants and 24 negatives).
The public Game remains `167ef832`, SHA-256
`ad6aae79b2ea9f77b1f3f39ca9d54875912ec409c4075919b291261c93a6e2ec`.
Optional BendTT kernel, external lawcheck/statechart, GPU and root Cargo/merge
gates remain unrun. No dependency/toolchain was added. Root/scoped guides,
RULES and native/frontier guides were reviewed; existing interfaces and workflows
remain applicable. This is compiled-Bend/host computational evidence, not a new
literal certificate theorem or kernel verdict.

Sources, exact roots, candidate ordering, trials, raw probes, unselected first
prototype/full-parent alternatives, validation receipts and manifests live under
`artifacts/pressure-feedback/`. Local repair materializes one small graph;
SQLite graph reconstruction uses an eight MiB cache and a 150,000-state cap.
There is no new aggregate memory measurement or hard pipeline memory guarantee.
The earlier 221 MiB observation belongs to its separately specified producer
workload and does not measure this repair/checking pipeline.

The next obligation is a complete checked continuation for every reachable
pending state, or further checked policy repair that preserves the required
coverage and eventually establishes closure. Current repairs resolve the seven
specific difficult histories while keeping established continuations; they do
not establish M2/M3 or infinite play.
