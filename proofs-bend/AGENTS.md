# Bend2 Tetris proofs

This directory is the Bend2 initiative. The user explicitly chose Bend2 here; the
parent's Lean/Lake instructions apply to the existing Lean initiative. All game
and proof sources here are `.bend`. Shell, Python and JavaScript run tools and
empirical checks; they supply no proof terms.

## Read first

1. `README.md`, `RULES.md`, `OBLIGATIONS.md`, and the parent `AGENTS.md` for scope and semantics.
2. `make guide` for this compiler's actual syntax; `./scripts/bend base` for Base.
3. The [bend-ldd agent skill](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/SKILL.md)
   and its [proof reference](https://github.com/nohzafk/bend-ldd/blob/ebff5fa1f732ef82cb453335de40d3837f4c57d1/references/proofs.md).
   This is the referenced community Bend2 skill, pinned for reproducibility.
   Resolve syntax disagreements against the pinned compiler and guide. Read its
   other references as needed; it does not override the user's instructions or
   authorize adding dependencies or publishing anything.
4. The parent's `.agents/skills/proof-building/SKILL.md` for proof work.

The variant and canonical-engine decisions are already supplied by the user and
parent guide. Do not request approval again for implementing those decisions.

## Documentation is part of every piece of work

For every implementation, proof, experiment, review or tooling change on this
worktree/approach, inspect and correctly update the relevant worktree docs in
the same change. Do this before declaring the task complete or committing it.
An experiment or failed check still needs its result recorded; unfinished or
resource-limited obligations must remain explicitly open.

- Update `README.md` for changed setup, commands, interface, representation or
  project structure. Keep its examples usable with the final implementation.
- Update `OBLIGATIONS.md` for changed claims, hypotheses, proof dependencies,
  source correspondence, established/open/refuted status, validation coverage,
  skipped checks and the next unresolved obligation. Identify the checked source
  revision or artifact digest when reporting evidence.
- For performance work, retain inputs, source/toolchain identities, parameters,
  raw results and rejected evidence under ignored `../artifacts/`. Update the
  relevant maintained documentation with the conclusion and limitations; do not
  commit generated reports or data without the user's instruction.
- Update this guide and the root guide when workflow, scope, conventions or
  required gates change. Update `toolchain.env`, commands and CI together when
  the toolchain changes, and rerun affected checks.

Completion gate: review the final diff against the relevant docs, remove stale
claims/examples, and report what passed, failed, was skipped or remains open.
If a reviewed document needs no edit, briefly record that assessment in the
task handoff; avoid filler edits to unrelated docs. Documentation must describe
the final delivered state, including corrections made after an earlier check.

## Game core and performance

Keep the fixed 20x10, hard-drop-only game in `Tetris/Game.bend`, behind the direct
`init`, `draw`, `play` interface. No hold slot, preview, hidden future order or
configurable rule framework. Use fixed column words and a seven-bit bag; retain
overflow until after clearing. Preserve the canonical orientation catalog even
where a label differs from geometric rotation (currently J's R90/R270).

The policy receives a `Turn` with the current piece and remaining bag membership.
It chooses rotation/column using only that information and history. Future draw
choices belong to the environment, after the current response. Never let a
certificate pick moves after inspecting later draws.

Use the bitboard core directly in proofs, or prove a bridge to an abstract model.
An unproved second model cannot certify the executable core. Treat constructors
and helper defs as internal: admitted states are built through the documented
interface, beginning at `init`. Initial validity and full successful-history
board normalization/liveness and seven-bit bag subset preservation are established. Named-piece prefix/full-bag
accounting and continuous epoch concatenation are established. Exact game-to-bag trace projection and automatic complete/partial bag partition
are proved. The partial endpoint uses the effective pre-draw mask (zero maps to
127); the trace premise retains the actual endpoint. Formal Rust correspondence
remains open. Bend has clear-path and next-step
local-contact proofs for hard drop; a concrete accepting certificate is required.

Throughput and the ability to prove facts about Tetris are joint requirements.
Keep geometric operations named and separable. Put proof-only specifications in
`Rules/`, reusable proof terms in `Proofs/`, and public claims in `LAWS.bend`,
outside the runtime path. Prove that any stored geometric metadata
matches the cells it describes. Retain and extend the cell-count, width, offset,
window round-trip, right-wall and O-transition-alias laws; do not remove or weaken them to
accept an optimization. Preserve their negative controls. Avoid opaque state
packing unless decoding and its correspondence are established and measured.
Keep window reading, local placement, window writing, line clearing and loss
testing as small pure operations with explicit contracts. If an optimization
changes those boundaries, supply refinement lemmas so Tetris proofs can still
reason about the geometric operation rather than compiler details.

Measure changes with `make bench`; record toolchain, workload, raw times, checksums
and source identity under ignored `../artifacts/`. A fast benchmark is evidence
about that workload. It proves neither a universal speedup nor survival. Avoid
parallel task overhead inside a single tiny game step; evaluate batching separate
games or successor states if later workloads warrant it.
Use `make compare` for paired ABBA comparisons against the initial Git baseline,
or `scripts/compare.py --baseline <commit>` for a later baseline. Read
`PERFORMANCE.md` for timing boundaries, both workloads, noise controls and the
retained rejected candidates. Source length, native throughput, boxed state size
and compressed text size are distinct measurements.

## Proof gates

- State guarantees and their purpose immediately above each `law`; do not weaken
  laws or change the domain to get a passing check.
- `LAWS.bend` contains only claims intended to be discharged; `PROOF.bend` fills
  every law. Open research goals belong in `OBLIGATIONS.md`.
- No holes, unchecked recursion, foreign implementations or floating point in
  the proof dependency closure. Effects belong in separate runtime harnesses.
- Run `make test` after relevant changes. `make check` uses the pinned Bend
  checker under 10 CPU seconds and 60 wall seconds; it requires both exit zero
  and the clean verdict banner. Resource exhaustion leaves an obligation open.
- The skill's stronger proof gate is `make verdict`. It uses upstream BendTT's
  kernel and needs a separate Lean 4.34.0 installation or a built `BENDTT` binary.
  Never call a plain-check result a kernel-verified proof. Do not install an
  additional prover or tool merely to make an optional gate pass.
- The skill also calls for lawcheck, mutation checks and a bounded statechart
  audit before certifying a state machine. Those extra tools are not bundled or
  installed. Record missing/unrun gates explicitly; the starter is not certified.
- Update `OBLIGATIONS.md` when claim coverage, trusted dependencies or checked
  engine revision changes. Run all default root workspace gates before merging,
  as required by the parent guide; report every skipped gate during isolated work.

## Concrete witness research

For whole-bag catalog pruning, follow
[BAG-CLOSURE-RANKS.md](BAG-CLOSURE-RANKS.md). Preserve exact option
and endpoint receipts. Keep additive catalog shards in digest order
and pass them with repeatable `--append` options when checking ranks.
Encode checked exhausted boards with the compact key when all ten columns
fit in bytes. Otherwise retain all twenty playable bits in each column using
the extended key. Check this encoding only after replay has confirmed a legal
exhausted boundary.
Run the rank fixtures when changing the checker or its input format.

Keep at most four actual Game workers in total across concurrent discovery,
replay, controls and experiments; count overlapping cohorts together. SQL/host
coordination also uses memory and CPU. Worker/data/cache caps and observed
command RSS do not establish a hard or aggregate process-memory bound.

Read `FIVE-BAG.md` for the checked five-bag return seeds and rejected closure.
Keep offline search controllers outside the proof closure and generated reports
under ignored artifacts. Record exact orders, bounds, score parameters and source/
toolchain identities. Recheck every candidate's actual draws, moves, successors
and line counts in Bend. Fixed-order returns are not an all-order Atlas: check
existential predecessor and complete-state policy closure, and retain failures.
Update the relevant maintained docs with each accepted or rejected experiment.

The checked table also supports arbitrary repetitions of either fixed stream;
`FIVE-BAG.md` states the precise mode and progress quantifiers. Keep this distinct
from arbitrary bag permutations/switching. `Policy.Follows` requires Some(Played)
at every step. Its reusable data certificates contain checked period execution
and nonempty evidence. Reuse generic period proofs when concrete type expansion
hits the fixed checker budget; preserve all claims and resource limits. Profiling
copies of the compiler are evidence tools only: final gates use the unchanged pin.

Read `PARALLEL-RETURN.md` before bounded online return work. Keep the environment/
player quantifiers alternating at every piece. Parallelize independent current-
piece obligations; a separate plan for each full permutation permits lookahead.
Use exact state keys, bounded memo eviction/recomputation and UNKNOWN on resource
exhaustion. Recheck actual successors and all seven choices. A boundary height
bound or supplied `Atlas` target is not certified safe without closure. Distinguish
generic ordinary-checker soundness, literal checked witnesses and compiled Bend/
host computational acceptance. Stream decision certificates by default; the
optional Bend cross-check materializes a shard. Retain search/replay parameters,
hashes and rejected/exhausted evidence, and update relevant docs in every change.

The native lane is documented in `NATIVE-RETURN.md`. For changes to Native*
producers, native streaming replay or frontier tools, run `make test-native-return`
as well as affected ordinary gates. Native source typechecking is not a
search-correctness theorem: only independently replayed positive programs may
count as accepted. Work units differ from the JS producer. Keep native and
legacy certificate formats separate, decode legacy origins explicitly at init,
and verify exported frontier words against actual replay rather than trusting
a digest alone. Record component RSS separately from whole-pipeline memory.
A larger finite entry result or candidate database is not a closed safe family;
preserve all five bag-boundary cell phases and the active infinite-play goal.


`SolidBoundary` and explicit DAG `--target solid` are documented in
`SOLID-BOUNDARY.md`. A native cache belongs to one fixed target kind/height for
its lifetime; use a fresh machine when either changes. Legacy graph reports
without a target mean `boundary`; unknown/null targets are invalid. Keep the
requested target bound in live producer headers/reports and replay the same
predicate in host and compiled Bend checks. Neither a hole-free profile nor
completed finite macrosteps imply safe-family closure.


Surface/macro-policy feedback research is documented in `SURFACE-CLOSURE.md`.
Keep endpoint-family hypotheses separate from the unchanged mid-bag rules. A
producer-only negative may be conservatively excluded for one explicitly recorded
candidate experiment; never promote it to a game-loss or impossibility theorem.
UNKNOWN stays open and is never excluded/cached negative. A changed target or
exclusion set requires fresh native cache lifetimes and exact source identities.
Reuse an earlier positive only after its actual leaves satisfy the current
candidate; invalidate and repair parents of excluded endpoints. A CLOSED worklist
label remains a candidate until independent exact-root, complete-edge, admission,
progress and closure checks plus the relevant formal workflow have passed.

For feedback resumes, preserve the prior database/ledger/source identities and
use a separately identified checkpoint. Schedule all five occupied-cell phases;
keep exact per-edge phase progression and initial-state repair visible. A changed
family/height must not inherit earlier producer-negative exclusions as facts.
Recheck old positive programs against the new candidate before reuse. Prototype
worklist labels and cycles are not a closed certificate; report the reachable
unchecked frontier and all unrun proof/backend gates.


Bounded-duration graph returns are documented in `BOUNDED-RETURN.md`. Keep exact
mode as the default; missing duration metadata means exact, and unknown/null
modes reject. Bind duration into live headers/reports and checker selection.
Early admitted target leaves below the root must not be cached as reusable
zero-step root programs. Fresh target/height/duration means a fresh machine.
Bounded path lengths can differ: do not apply the exact-horizon path-count or
endpoint collectors without adapting and checking their semantics. Native/host
changes require `make test-native-return`; only independently actual-replayed and
compiled-Bend-accepted positives count. Longer search horizons may exhaust their
budgets even when a shorter strategy exists; UNKNOWN remains unresolved.


`VARIABLE-FRONTIER.md` documents duration-aware endpoint extraction. Require a
matching compiled-Bend receipt plus full actual row replay, and collect only the
requested root's reachable terminal edges. Stored unreachable nodes must still
pass replay. Keep exact 44-byte state keys and actual placement duration; never
interpret physical terminal-edge records as draw-order counts. Production
collection uses disk marks/SQLite, not an expanded tree or in-memory endpoint
set. Preserve recorded source/digest provenance and partial failure outputs;
census membership is not a safe-family or closure proof.

Exact external-memory targets are documented in `EXTERNAL-TARGET.md`. Freeze
their source/target identities and guard exhausted bag plus full column bounds
before constructing compact boundary keys. Transfer old positives only after
checking complete old-target inclusion; do not transfer target-specific
negatives without a separately checked sound transfer. Independently replay all
actual leaves, check every full-word leaf in the exact SQL family, and retain
canonical compiled Bend acceptance against
the small exact leaf Atlas and its controls. This finite inclusion is not a
kernel or host-codec/backend theorem. Keep host-export provenance truthful:
record actual producer dependencies and retain explicit strict-target/Boundary/
membership/leaf-Atlas validation receipts. Install accepted continuations
only in a separately identified checkpoint and recheck complete closure/entry.

For checked positive-subgame banks, follow `PHASE-REUSE.md`: bind the accepted
source table/program and exact target, reconstruct every imported row and exact
rank/full-state fact, and retain immutable prefix identities. Bound imported
plus newly emitted rows together. A cached false target-membership result is
not a losing-game fact. Promote lookup optimizations only after equal-certificate
comparisons; preserve slower candidates and their evidence.

For component selection and timeout recovery, follow `BANK-FOLD.md`. Relevance
matches do not settle adversarial branches. Bind the actual source prefix and
suffix, preserve official UNKNOWN attempts, and independently check complete
root-reachable projections plus exact leaf inclusion before reusing any captured
positive. Require coverage of every imported row; keep original row caps.

For per-board current-piece response reuse, follow `CURRENT-PIECE.md`. Check
the actual first placement as well as every transitive component row; bind each
bank to its source receipts and preserve reference relocation exactly. A bank
of six responses leaves the seventh choice open. Recheck the complete root
strategy with all available pieces before installation, even when components
were already accepted. Keep earlier attempt statuses separate from later
certificates that settle a finite claim.

For high-dependency phase-six work and static membership filtering, follow
`PHASE-SIX.md`. A prefilter may reject candidates, but every possible hit still
requires exact SQL. Check every stored member, retain false-positive/guard/
corruption controls, and bind the fixed data/module/target identities. Preserve
equal-certificate comparisons before selecting an optimization. Freeze a new
feedback experiment when changing an untrusted search-call cap; preserve earlier
UNKNOWNs and keep ordinary proof-checker limits unchanged.

For all-phase dependency batches, follow `ALL-PHASES.md`. Freeze phase quotas,
rank ties and the complete source checkpoint. A relevance path may depend on a
future piece and is only a search hint. Recheck each selected projection before
importing it; empty banks accept no root. Preserve all phase-specific UNKNOWNs,
and require full seven-choice root acceptance before installation. Report the
phase distribution of new positives and the exact selected-closure audit rather
than inferring closure from a larger program count. Bind unchanged membership
optimizations to their earlier complete validation and comparison receipts.

`RESPONSE-RECOVERY.md` records seven subsequently checked captures and five
UNKNOWN retries. Keep captured-subgame acceptance separate from full-root
acceptance; a retry with no accepted root must leave its checkpoint unchanged.

For native SQLite IO, read `SQLITE.md` and the pinned vendor manifest. Keep
foreign effects outside every proof closure; do not bypass ordinary checker
rejections. Preserve upstream file hashes and document local patches. Use native
read-only prepared statements for external disk targets, full-word guards before
key construction, and explicit returned errors. Run `make test-sqlite` after
adapter/vendor changes; compare workloads and recheck certificates before replacing
an accepted backend. The vendored JS/Wasm lane has separate uninstalled dependencies
and does not support filesystem database paths in Bun. Do not import whole database
images for point lookups or claim a throughput/hard-memory improvement from vendoring.

For the experimental SQL DAG runner, follow `SQLITE-DAG.md` and run
`make test-sqlite-dag` plus `make test-native-return` after producer/controller
changes. Its leaf pause uses exact duration and a fixed SQL family/cache lifetime.
Native work units differ from JS Game calls. Bind C/JS effects as well as Bend
sources, retain raw UNKNOWN/partial output, and require independent exact SQL/
leaf-Atlas checks before installing any positive. Fixture positives and a
typechecked pure overlay are not a search-correctness or survival theorem.

For native bitset acceleration, follow `NATIVE-PREFILTER.md` and run the complete
`make test-membership-bits` gate against the identified database/descriptor pair.
Bind data, descriptor, loader and hash identities; preserve full-word guards
before hashing and exact SQL on every possible hit. Recheck differential/false-
positive controls and retained complete certificates/row prefixes before making
a performance decision. Keep raw mode available. Native work budgets are
experiment parameters; ordinary proof limits stay unchanged. Source/codec/backend
claims require their own proofs, and fixed payload size is not a process bound.

For native early SQL returns, follow `SQLITE-BOUNDED.md` and run
`make test-sqlite-bounded-dag` plus the existing native/exact-SQL regressions.
Require positive root progress, keep early leaves out of the zero-move winning
memo, and resume after a missed intermediate boundary. Bind bounded duration
explicitly in reports/checkers. Recheck complete leaf membership and canonical
Atlas acceptance with both full controls; use duration counts and the existing
disk `(state,duration)` census for mixed-length programs. A captured subgame or
composition of existing programs does not settle its UNKNOWN source root.

For finite whole-state closure search, follow `POOLED-CLOSURE.md` and run
`make test-state-universe` after producer/checker/closure changes. Keep all eleven
words, explicit actual-init bag 127 and complete current-piece/move coverage.
One chunk or an import/propagation checkpoint is not a completed universe.
Require independently matching all-move sets and an actual closure check before
accepting a nonempty candidate. For an empty claim, run the separate exclusion
checker against the complete coverage receipt, raw/imported edges and every
available-piece/earlier-rank witness. An empty result and its witnesses
exclude only closed policies confined to that exact checked corpus, never
unrestricted Tetris states. Fresh universe extensions reinstate all states;
preserve former removals as separate evidence. Bind source/universe/action
identities on capped resumptions and retain partial output under fresh names.

For boundary-interface saturation, follow `BOUNDARY-INTERFACE.md` and run
`make test-boundary-interface` after changing its producer, replay or union
checker. Positive membership in an intermediate corpus is not a safe response
certificate. Check every rejected piece against all forty actual Game moves;
keep the actual nonzero remaining bag, exact full-state lookup and complete,
nonoverlapping shard coverage. A composed exclusion reuses a separately checked
old rank witness; bind that dependency and verify the entire boundary SQL export.
Its scope is the exact union only. A six-piece projection must be complete in
both directions against its full source corpus, with exact origin/state and
source hash checks; compose old ranks and bag-zero partitions using that full
corpus, not its projection. All restricted suffix-search failures and
timeouts remain UNKNOWN; do not promote partial responses or change checkpoints
without complete fresh actual/SQL/canonical acceptance and existing controls.

For whole-state suffix-bank reuse, follow `SUFFIX-BANK.md`. An accepted root's
physical table can contain unused rows whose leaves miss the current target;
an exact row/state/rank index is still an untrusted search hint. Require fresh
complete root acceptance before installation, and retain rejected originals and
separate repairs. Bound live generated/imported positive data, not merely memo
entries or final emitted rows: a prototype worker exceeded one GiB, and later
controls show substantial runtime-collection sensitivity. New accepted
intermediate states require fresh all-move closure; prior corpus exclusions do
not transfer automatically.

For bounded suffix-plan IO, follow `DISK-SUFFIX.md` and run
`make test-disk-suffix-plans` after changing its store or reference encoding.
Count all generated plus imported rows, including unused provisional successes.
Tagged spool references are not certificate IDs: require root projection and
the normal full actual/SQL/canonical acceptance pipeline. Row/work exhaustion
and interrupted output remain UNKNOWN. Explicit disk caps do not bound runtime
RSS; retain collection controls and adverse measurements rather than attributing
a memory improvement solely to a representation change. Root-reachable hint
indices still require full independent candidate acceptance.

For complete entry-prefix expansion and partial-bag recovery, follow
`ENTRY-PREFIX.md`. Check complete prefix alternatives independently, and keep
unreplayed frontier negatives UNKNOWN. A recovered component needs every actual
row/order, exact SQL leaf inclusion, canonical acceptance and both full controls;
check its actual first action separately. Preserve original capped attempts and
source spool prefixes. Partial-bag successes are not READY boundary roots or safe
sets; recheck the full seven-choice root before any checkpoint installation.

For checked per-piece search and fixed-first-placement partitioning, follow
`ENTRY-RESPONSES.md`. Bind each frozen hint extension to its accepted components
and independently check complete source-row/index/filter coverage. Fixed first
moves partition an existential response search; exhausted and unattempted
branches do not establish losing facts. Preserve each branch's own budgets and
UNKNOWN output. Require actual first-action and full suffix controls, then fresh
complete seven-choice acceptance and standard census before monotone installation.
A new table's states do not inherit an old whole-corpus exclusion unchecked.

For the post-entry complete corpus and boundary-union exclusion, follow
`ENTRY-CLOSURE.md`. Include every identified accepted table in the frozen union,
check the exact source set and retained IDs, and reinstate previous removals.
A partial closure queue, even with actual init still active, is not a nonempty
closed certificate. Finish propagation and complete independent move replay
before the separate ranked exclusion audit. First-unsupported-piece priorities
remain relative to the checked corpus and cannot be promoted to game-loss facts.

For first-S response repair, all-choice composition and terminal-memo memory
controls, follow `S-RESPONSES.md`. Retain adverse RSS and partial killed-worker
prefixes; scheduled collection and entry caps are not memory guarantees. If
terminal results are not memoized, explicitly skip false rank-zero candidates
and reserve terminal reference zero for an admitted target. Check equal known
certificate bytes, actual first moves, full actual/SQL/canonical controls and
resource-limit UNKNOWNs before using a producer variant. Unpaired observations
or equal provisional spools do not prove universal speed or bounded memory.

For alternate first placements and strict supported-root target preparation,
follow `ALTERNATE-RESPONSES.md` and `READY-TARGET.md`. Skip queued alternatives
only after a response passes complete suffix/first-action checks; skipped and
capped moves are not losing facts. Preserve the source checkpoint and distinguish
exhausted empty-boundary membership from actual init with bag 127. A stricter target
requires fresh caches, target-specific imported suffix eligibility and full leaf
membership/acceptance controls. Preserve new policy alternatives separately from
old selected programs and require explicit closure plus initial entry; READY
labels and membership in the old target do not establish either.

For target-specific selected suffixes, follow [C-SUFFIX.md](C-SUFFIX.md). Recheck
actual terminal membership against the new target and complete eligibility/index
equality; distinguish finite stored-program rejection from unrestricted search.
A checked hint index still requires full fresh candidate acceptance. Bind any
new target prefilter to its own descriptor/database, retain complete member and
invalid/corrupt/forced-hit controls, and compare equal bounded search/spool
outputs before using it. Preserve killed partial searches as UNKNOWN and record
last progress as a lower bound, not final work or a certificate.

For C-specific first-placement alternatives and mask cuts, follow
[C-FIRST.md](C-FIRST.md). Infer a partial-bag suffix's rank from its actual mask
and retain a known-positive full acceptance plus work/row UNKNOWN controls.
A missing-mask obstruction is scoped to its frozen suffix cut and horizon;
it cannot reject later entry or unrestricted Tetris. Keep actual-init prefix
reachability separate from universal safe entry and policy closure, and bind
new requests to their source policy, complete-state witnesses and target bank.

For complete suffix searches from the actual-init prefixes, follow
[C-PREFIX.md](C-PREFIX.md). Bind every root to its original online prefix and
validate all remaining orders against C before importing positives. An uncapped
producer failure is still UNKNOWN without an independent losing certificate.
Extend banks separately, check complete source/eligibility/index equality, and
keep partial-bag root counts separate from READY boundary programs. New states
require fresh all-move corpus coverage; alternative reachable prefixes still
need compatible earlier choices and full online root acceptance before entry.

For complete small prefix frontiers and missing-mask repair, follow
[C-MASK58.md](C-MASK58.md). Check both finite frontier directions and retain a
semantic missing-successor control. A fixed-bank bridge exclusion needs every
move for an available rejecting piece at every frontier state, plus full state
coverage and a false-miss control. Its negatives do not transfer to an enlarged
bank. All mask support remains necessary only; board-specific responses and
compatible earlier choices still require full online root acceptance and closure.

For board-specific prefix feedback, follow [C-FEEDBACK.md](C-FEEDBACK.md). Capture
full parent/child states and actual prefix witnesses under explicit row caps;
keep dropped offers distinct from omitted-state counts. Check equal baseline
choices/counters/spool bytes, every retained binding and all moves for each
represented unsupported draw, with a rebound forged-parent control. A capture
sample is not complete branch coverage. Skip queued alternatives only after full
candidate acceptance, and check new banks independently before matched feedback.
A resolved parent/draw response leaves other draws and earlier compatible choices
open; require complete root acceptance plus safe closure before survival claims.

For five-piece parent composition, follow [C-PARENT-FIVE.md](C-PARENT-FIVE.md).
Bind all selected child tables/rows/moves and any fresh dependencies beyond the
base bank. Infer prefix length and remaining depth from the actual bag; do not
hardcode three drops/four remaining in origin checks. Recheck the complete
composed root over every remaining order and both full controls, plus a rebound
forged-prefix control. Preserve earlier UNKNOWN source roots and use the final
provenance-bound bank descriptor; conditional T/O coverage is not universal entry.

For a complete initial-piece response, follow [C-FIRST-T.md](C-FIRST-T.md). Fix
the first action before later draws, compose every available second-piece parent
with exact source/row/move identities, and recheck the full remaining-order graph
plus actual-init first action, SQL inclusion and both leaf controls. Include a
forged legal first-action and an available-branch mutation control. Preserve
older UNKNOWN attempts when a later certificate settles one finite case. One
accepted initial piece is not all-seven coverage or safe target closure; use
fresh bank/cache lifetimes and complete bank checks before subgame reuse.

For global opening profiles and conditional I continuations, follow
[C-I-RESPONSES.md](C-I-RESPONSES.md). Bind every ranking to its exact frozen bank;
producer support counts are discovery hints, never losing certificates. Freeze
parent/draw alternatives before searches, preserve uncapped UNKNOWNs, and skip
queued alternatives only after full acceptance. Compose earlier choices only
when all current-piece interfaces are compatible. Recheck actual prefixes,
all remaining orders and full controls, then independently check any new bank.
A conditional five-piece policy is not a complete initial-piece response, and
neither response nor target membership establishes safe policy closure.

For whole five-piece parent searches and spool recovery, follow
[C-L-RESPONSES.md](C-L-RESPONSES.md). Bind request ranks to actual bag masks and
freeze complete alternative sets and work limits. Keep four Game workers total,
including acceptance. Recover only separately projected positive components,
binding source spool/report/root and external catalog identities. A recovered
rank-three root needs an actual four-drop prefix, all six future orders, exact
SQL and full canonical controls, plus a rebound forged-prefix control. Preserve
empty scans and source UNKNOWN/capped attempts. Recheck whole parents and initial
cases after bank changes; equal certificates do not establish a speedup or safe
closure. Retain adverse full-checker RSS alongside query measurements.

[C-I3-RESPONSES.md](C-I3-RESPONSES.md) extends this workflow through rank-two
recovery. Bind a rank-two root to an actual five-drop prefix and check both
remaining orders. Keep separate larger-budget attempts within the existing
sixteen-million-call/fifty-wall-second discovery ceiling; uncapped UNKNOWNs
are not negative certificates. A post-search planner check must not be described
as having scheduled the original batch. Use the final checked bank's own
identities and fresh positive/negative disjointness receipt when reusing it.

For finite current-bag return obstructions, follow
[RETURN-OBSTRUCTION.md](RETURN-OBSTRUCTION.md) and run
`make test-return-obstruction` after producer/verifier/protocol changes. A negative
node selects an available adversarial piece and must cover all forty responses,
with exact older rank-decreasing successors or actual terminal nonmembership.
Keep invalid moves distinct from top-out; never omit a legal response. Require
actual prefixes, full-word guards, exact target/source/certificate binding and
semantic rebound controls. Producer failure, caps and missing hints remain
UNKNOWN. Negative indices are valid only for the same exact target and current-
bag horizon; they cannot reject later entry or a larger target. Preserve old
UNKNOWNs and separate reviewed host induction from formal Bend/kernel soundness.

For negative-fact reuse and batch scheduling, follow
[NEGATIVE-REUSE.md](NEGATIVE-REUSE.md). The inner-loop lookup prototype was not
promoted: fewer Game calls did not give a stable runtime benefit. The public
whole-root planner requires prior independent receipts and an identical complete
origin, exact target and current-bag horizon. Different prefixes remain queued;
internal-row/different-history reuse needs fresh origin/certificate checks.
Extend `make test-return-obstruction` for planner/protocol changes. Preserve
fixed-cohort parameters, raw timings, unknown/capped outcomes and all full
positive controls; compare equal certificate bytes and retain rejected evidence.
A single offline cohort's timing is not a speedup, and a skipped prechecked root
is not a new negative certificate or safe policy.

For compositional negative witnesses, follow
[OBSTRUCTION-FOREST.md](OBSTRUCTION-FOREST.md) and run
`make test-return-obstruction-forest` after wrapper, branch checker or protocol
changes. Only the full wrapper replays every flat component afresh; the internal
branch stage and supplied receipts alone cannot establish acceptance. Require
all forty responses, exact complete successors, strict bag-rank decrease and
complete root reachability. Each component retains the existing limits; the
forest's combined certificate input is capped at one GiB. Respect four total
Game workers across overlapping cohorts. Keep failed proposed decompositions
and source UNKNOWNs separate from later fully checked finite obstructions.

For bounded suffix imports, follow
[BOUNDED-SUFFIX-REUSE.md](BOUNDED-SUFFIX-REUSE.md) and run
`make test-bounded-suffix-plans` after store changes, plus affected actual/
canonical checks. Include extra budget in import identity and remaining horizon
in search memo identity. Charge copied/partial/unused rows to the same cap;
preserve source hashes, eight-FD bounds and postorder relocation. A rank-lifting
storage test is not a universal theorem or actual play of another bag. Recheck
origins and full bounded/SQL/canonical acceptance for every positive. Never
transfer an exact-current-bag obstruction into a longer-horizon rejection.

For conditional multi-root sources, follow
[PREDECESSOR-BANK.md](PREDECESSOR-BANK.md) and run
`make test-suffix-root-bank` after verifier/protocol changes. Every stored row
must pass complete actual replay and per-root canonical acceptance with both
leaf controls, independent SQL inclusion and exact raw-byte index reconstruction.
Only the full wrapper establishes complete range coverage. Dispatch the new
source kind separately from legacy single-root eligibility checks; require an
independently reconstructed union before using a composite bank. Source
admission and all-row finite soundness do not prove actual-init reachability,
inverse completeness, target closure or survival. Keep per-command work/wall
and combined positive-row caps, plus four total Game workers across overlapping
cohorts. Record phase restrictions as restrictions of the exact hint lane;
uncapped missed-hint searches remain UNKNOWN. A raw generated component needs
actual-prefix and full acceptance controls before bank inclusion. Preserve
failed drafts and externally capped final reproductions separately.

`J-RETURN.md` records literal promotion of a small recovered witness. Bind typed
Bend rows, leaves and prefix records to their accepted captured bytes, review
new statements before proving them, and include the module in the ordinary
proof entry. Check defective responses, leaves and origins. Keep concrete
actual-prefix reachability distinct from guaranteed entry for all draw orders;
a literal finite return does not establish target continuation or closure.

For clearing inverse experiments, follow `CLEARING-PREDECESSORS.md`. Full-row
insertion and piece subtraction only propose candidates: require actual forward
replay with exact lines and complete successor, then all-current-piece joins.
Height/cell/seed restrictions and incomplete offers are search choices, never
negative Tetris theorems. Emit only completed positive nodes, preserve capped
offers separately, and independently check every row before an exact bank
union. Re-evaluate phase exclusions against the new bank identity. Inspect raw
positive spools after UNKNOWN cohorts, but require actual-prefix/full acceptance
before recovery. Keep entry, phase coverage, geometric connectivity and safe
closure as separate obligations.

For harvesting complete groups from capped offers, follow
`PARTIAL-OFFER-HARVEST.md`. Reconstruct every parent/response/child binding,
compact only complete programs, independently accept every physical row and
rebuild the exact old-first union. Do not count raw offers as positive facts or
transfer UNKNOWNs into negatives. Check cell phase before repeating entry cuts.

For mask-sharded predecessors and literal initial returns, follow
`FIRST-BAG-FRONTIER.md` and `T24-RETURN.md`. Count exact roots separately from
physical/dependency rows and the general bank. Carry missing known positives
with fresh full checks; a cap-induced miss is UNKNOWN. Evict source handles
before hashing/opening so transient descriptors also respect the eight-FD cap.
Record parent and temporary merged-height restrictions separately from Game.
Large literal compositional proofs may have a separate default ordinary entry;
retain the same ten-CPU/sixty-wall per-entry limits and semantic claims. Require
clean blind statement review, exact literal/data binding and wrong-origin,
target-leaf and available-response rejection controls. Finite first-bag programs
need complete all-seven initial coverage and target closure before survival.

For the rejected temporary-height refinement and next capped-group recovery,
follow `MERGED-HEIGHT.md`. Compare unchanged lower-rank inputs and complete raw
offer relations, not only final row counts. Exact table-byte equality reuses
only its previously accepted data, not a new producer soundness theorem. Count
unmaterialized complete groups as candidates until bounded dependency copying
and fresh full all-row acceptance succeed. Preserve caps and rejected variants.

For complete capped frontier-group reuse, follow `TAIL-PREDECESSORS.md`. Audit
the exact SQL difference from emitted roots and complete shard coverage in both
directions. Preserve original child-catalog identities; recovering rank-three
groups does not propagate a newer rank-two bank. Charge dependencies and partial
imports to each command's row cap, independently check every physical row and
reconstruct the exact distinct-state union before reuse. Recheck complete actual
origins/orders for new initial responses and keep closure separate.

For balanced source scheduling, follow `BALANCED-PREDECESSORS.md`. Keep
current-piece joins complete before accepting a parent; source-order cap misses
are UNKNOWN. Freeze child catalogs and audit exact source-root/lane accounting
for uncapped commands. Propagate only affected mask supersets while preserving
older accepted programs, and independently reconstruct each source union before
reuse. A four-cell conditional state need not be a legal first tetromino: require
an actual-init all-action census and full origin-bound response acceptance. Any
future offer partitions/joins must retain their own caps and full exact keys;
routing hashes cannot substitute for membership or certify completeness.

For complete retained bucket/window joins, follow `BUCKETED-PREDECESSORS.md`.
Freeze per-piece child ordinals, route only by the full parent state, and keep
exact SQL keys. Independently check window/bucket coverage, source-row bounds,
both join directions, selected duplicate policies and complete root bindings.
Keep the join's input/retained-offer caps as well as each copy's combined row
cap. Capped/missing windows stay UNKNOWN; test rebound routing and broken
available responses. Audit exact source unions before propagation and preserve
older programs. Check endpoint cell phase before applying hints to another bag;
phase-eight current-bag sources do not certify phase-six continuation. Concrete
boundary queries require their own origins and complete seven-choice acceptance.

For merged search hints, follow `FRONTIER-HINT-INDEX.md`. Preserve legacy row
eligibility and source identifiers. New all-root sources may contribute every
physical row only after complete independent acceptance. Reconstruct the raw
state/source/row union independently of receipt-index imports, check both SQL
directions and the prior frontier census, and reject rebound wrong references.
Reusing identical T24 bytes does not add a new initial response. Keep source
eviction before hash/open operations, including transient descriptors. Boundary
misses at a fixed suffix cut stay UNKNOWN; any positive needs its own concrete
boundary origin and full current-piece acceptance before seven-choice assembly.

For later-bag literal continuations, follow `PHASE-SIX-CONTINUATION.md` and the
default `Examples/T24LeafJReturn.bend` entry. Choose endpoint phases and cell
bounds from the actual prior boundary; the eighteen-cell seed bound covers the
current T24 leaves, not all states. Preserve compatible old positives omitted by
capped scans with fresh complete acceptance. Bind literal proofs to frozen
reviewed statements and every accepted source edge. A specific boundary/J
program with one exact terminal board remains conditional: require all seven
current pieces and continuing target closure before claiming a safe set.

For boundary retries and late-clear hints, follow `BOUNDARY-RESPONSE-REPAIR.md`.
Distinguish fixed suffix cuts, full-current-bag searches, fixed first moves and
resource UNKNOWNs. Keep discovery plus export replay inside the same command
cap. Taller conditional sources need complete fresh acceptance and full U32
keys; neither their generation nor cut exhaustion proves inverse completeness.
Bind filter lifetimes to the exact index identity, independently cover every
member and retain exact SQL after possible hits. Test rebound zero and forced-
positive filters. Query component RSS is not an aggregate memory guarantee.

For taller mask propagation, follow `TALL-TWO-PIECE.md`. Use sparse exact
row insertion and controls over the actual child-word/removal-mask domain.
Keep source, parent and temporary-height limits separate from the twenty-row
Game. Parent buckets require full-key routing, complete current-piece joins,
frozen input accounting and both-direction root/group audits. Preserve every
old eligible program and raw offer. Exact coverage of retained inputs and known
positive facts is not inverse completeness; finished fixed-cut misses stay
UNKNOWN. Test all actual prior-program terminal states before claiming its
next-bag continuation, and require all seven current pieces plus target closure.

For collective row coverage, follow `OCCUPIED-ROWS.md`. The occupied-row OR and
its preservation through actual clearing are proved, given collective prefix
coverage on entry. This permits individual column holes and covers raw overflow;
it is not a per-column solidity or liveness invariant. `OCCUPIED-HISTORY.md` now
establishes canonical hard-drop/play preservation and actual-init successful
history induction. Globally gapped boards are excluded only from an actual-init
reachable carrier; their raw conditional programs remain valid facts. Preserve
old banks and require separate exact audits/acceptance for any filtered index or
producer change. `HEIGHT-TRANSITIONS.md` establishes exact height/line balance
for actual clearing initialized from a packed board, including insufficient fuel,
and the canonical fitting-merge and successful-play height bounds. Keep correct
mask/done initialization, collective packedness and reported lines explicit.
`HEIGHT-ENVELOPES.md` establishes accumulation along actual successful histories
and the endpoint-cap parent/temporary formulas. Bind used/remaining counts to
actual history segments and keep the current drop in the temporary remaining
count. The seven-drop height-four-to-eight table is arithmetic, not a strategy.
Use a new identified experiment before applying these necessary bounds to a
producer; preserve earlier banks/UNKNOWNs and check complete inverse/action/join
coverage separately. These theorems do not make the retained bank inverse-complete
or prove safe closure or universal initial entry.

For reflection-target experiments, follow `REFLECTION-TARGET.md`. Reverse full
columns and swap S/Z and L/J piece identities and bag bits together, respecting
actual canonical rotation labels. No general reflection theorem is assumed:
require fresh complete actual/SQL/canonical acceptance of every transformed row.
A larger target requires exact old-target inclusion before positive reuse;
old target-specific negatives do not transfer. Preserve old source IDs and bind
new filters to their own immutable indices. Count complete mixed-piece AND
joins separately from whole-program reflection, keep input-offer and combined
positive-row caps, and require fresh acceptance before admitting a new group.
Keep actual-origin all-piece boundary coverage and safe closure distinct from
conditional source counts or finished fixed-cut searches.

For complete mixed windows, follow `MIXED-WINDOW-JOINS.md`. Freeze actual raw
source identities and ordered input ranges. Bound each window before routing;
check both lanes, every full-state bucket and complete window/source coverage.
Bucket joins keep both input and retained caps and require independent exact
duplicate-priority/full-tuple/new-group audits before copying. Charge every
copied or unused row; check actual parent/child/line provenance as well as full
canonical acceptance. A routing hash never replaces a full-state SQL key.
Ordinary literal Program witnesses establish conditional local leaf-family
existence, not host-decoder equality or shared memoryless closure. Bind reviewed
statements/data to exact accepted rows, retain semantic negative controls and
per-entry proof limits, and keep external target membership separate. Preserve
gapped raw positive facts while excluding them from an actual-init reachable
carrier. Once retained inputs are exhausted, address inverse/action completeness,
unrestricted obstructions or a separately identified target/horizon rather than
promoting fixed-cut UNKNOWNs or conditional state counts to survival claims.


For full-row reconstruction, follow `ROW-RESTORE.md`. Restoration inserts known
full rows using the original coordinate mask; require selected occupied bits /
full rows and sufficient actual-clear fuel with correct initialization. The raw
32-bit laws include overflow and need no packed/live premise. They do not give
a left inverse on arbitrary children, unknown-mask recovery or inverse search
completeness. Prove the host insertion bridge and mask/action/window coverage
separately before treating an inverse miss as exhaustive. Keep Game runtime and
existing banks unchanged unless a separately identified experiment revalidates
the relevant producers, certificates and resource caps.


For proof-workflow maintenance, follow `PROOF-TOOLING.md`. The mutation gate
freezes complete source bytes, checks a fresh positive once per distinct entry
per run, and gives every mutant an independently verified source copy. Reuse
only an unchanged in-run baseline, preserve exact failure locations and retain
every registered mutant check. `--positive-per-mutation` is the explicit comparison
mode. `make test-proof-cases` guards snapshots, verdicts, baseline failures and
cross-run freshness, and is included in the default suite. Source/checker drift
invalidates the run. Keep ordinary checker limits unchanged; proof compression
must preserve public laws and their hypotheses. This authorized two–three-turn
maintenance interval does not replace the active safe-set/initial-entry goal.


For proof-entry loading, follow `PROOF-IMPORTS.md`. Keep the shared entry list
in `scripts/proof_entries.py` complete for both ordinary and optional kernel
gates. Every source in the pure formal corpus must be reachable; add small
literal examples to `Examples/ALL.bend` and keep oversized fixtures separately
bounded when needed. Do not reimport unused example checks into `PROOF.bend`.
Keep the FiveBag witness dependency until its actual uses are accounted for.
Import coverage is not proof validity: all entries still need real Bend checks,
and `make test-proof-entries` must retain its false-literal control. Preserve
all laws, premises and proof bodies when reorganizing imports, and independently
audit the complete before/after checked source/claim union.


For repeated word-constructor congruences, use the contracts documented in
`PROOF-CONSTRUCTORS.md`: `WordEq.cons` retains the shared head and equal-tail
evidence; `WordEq.u32` wraps equal exactly-32-bit payloads. Keep erased
arguments and non-erased evidence consistent with Base. Mechanical folding
must reconstruct the original proof expressions and preserve all existing
statements, premises and witness arguments. Retain the three helper-contract
mutants and their scoped failures. Smaller source is not automatically smaller
gzip output or faster checking. The requested three maintenance turns are
complete with their final gates passed; resume the active inverse-completeness
and safe-set/initial-entry work rather than extending maintenance indefinitely.


For inverse clear-mask support, use [ROW-SUPPORT.md](ROW-SUPPORT.md) and
`Rules/RowSupport.sprite`: actual occupied rows in original pre-clear coordinates,
including overflow, rather than the coarser four-row band. Normalization is
required for new-full-row inclusion and the sprite-row line bound; the generic
OR-overlay frame requires none. Preserve all Nat columns/raw primitive clipping
semantics and arbitrary-row observation. Do not infer legal play, init reachability,
complete inverse enumeration or safe closure from support inclusion alone. Retain
the eight focused mutants and three literal negatives when changing this bridge.


For inverse parent geometry, follow [PARENT-RESTORE.md](PARENT-RESTORE.md).
`Rules/ParentRestore.restore` inserts original-coordinate full rows before erasing
retained sprite cells. Generic OR reversal needs corresponding-column disjointness;
actual merge needs a live parent; actual clear/play recovery also needs parent
normalization. A raw `Played` result does not imply parent liveness. Recover only
the board; keep bag/draw provenance separate. Metadata inference and enumeration
coverage remain separate obligations. Preserve the ten mutants and five literal
negatives; do not promote a correct reconstruction function to inverse completeness
or safe closure without the additional coverage/certificate evidence.


For finite clear masks, use [SUBMASKS.md](SUBMASKS.md). The bounded game entry
is `Rules/Submasks.actual`, which intersects the placement band with actual
sprite rows before enumerating at most sixteen masks. The general `masks`
helper is exponential on dense arbitrary support; do not use it on unvalidated
imported data. Membership completeness for the actual full-row mask requires a
normalized parent, while the size bound requires no validity premise. Preserve
original row coordinates, zero/high-bit cases, ten mutants and four negatives.
Fixed-metadata mask coverage does not establish complete geometric/host inverse
enumeration, candidate legality, safe closure or initial entry.


For complete geometric board-predecessor coverage, follow
[INVERSE-GRID.md](INVERSE-GRID.md). Traverse all forty actions and shifts 8–31;
`Rules/InverseGrid.parents(child,piece,move,shift)` is parent-independent and
returns at most sixteen entries. The full 15,360-slot bound concerns candidate
occurrences, not distinct/legal/reachable boards or aggregate memory. Actual
successful predecessors from live normalized parents are covered; keep every
premise. Admit and replay candidates through actual Game before calling them
legal predecessors. INVERSE-STATE subsequently supplies pure bag/draw coverage
and an exact replay gate; host traversal correspondence remains separate. Do
not relabel old restricted-producer UNKNOWNs as LOSS merely because the new
carrier is complete. Preserve ten mutants and five negatives. Keep the
full safe-closure and actual-init entry goal intact.


For full-state inverse work, follow [INVERSE-STATE.md](INVERSE-STATE.md).
`Rules/InverseState.bags` retains both zero-refill and restored-piece-bit masks;
`bucket` attaches the supplied previous bag to at most sixteen geometric parents.
`accept` validates the parent then executes actual draw/play and exact whole-state
matching. Keep the complete bag word and ten full U32 columns. Unfiltered buckets
are not legal/reachable predecessors: apply the gate and use the bag list. Preserve
valid-parent and actual-success premises, eleven mutants and five closed negatives.
The 40-action/24-shift/2-bag/16-entry carrier bounds candidate occurrences, not
aggregate memory or execution cost. Host iteration/import correspondence and old
restricted producers remain separate; UNKNOWN remains UNKNOWN. Keep the full
safe-closure and actual-init entry objective intact.


For streamed complete-carrier jobs, follow [INVERSE-TRAVERSAL.md](INVERSE-TRAVERSAL.md).
Use `research/InverseApi.bend` with `inverse-carrier.mjs` and `scan-inverse.mjs`;
run `make test-inverse-carrier` after changing that bridge (also part of the
default suite). Each command shares work/wall/row limits across at most 64
queries, visits explicit action/shift/bag intervals, retains at most sixteen
candidate states per bucket, and emits fixed 60-byte full-state occurrences.
Keep fresh paths, exact source/API/input/output identities and the fifty-second
external Game limit. At most four actual Game processes overlap, including
fixture workers and default integration checks. Complete intervals do not prove
a safe policy; caps/missing receipts stay UNKNOWN. Every prospective Program
source still requires normal all-row/all-choice/target/canonical acceptance.
Host/backend correspondence, safe closure and actual-init entry remain open.
The four-worker fixture belongs in the serial `test` recipe after its earlier
prerequisite guards; do not add it as a parallel prerequisite. This keeps its
four processes from overlapping those guards under `make -j`. Separate research
cohorts still require explicit global worker accounting.

For one-piece inverse program production, follow
[INVERSE-PROGRAMS.md](INVERSE-PROGRAMS.md). Use all ten column words and the
full bag word for routing and grouping. Keep deterministic complete-choice
rows, raw occurrence and source receipts, and prior index references. Run
`make test-inverse-programs` when changing the producer. Candidate source
reports require the standard full exact admission before index inclusion.
For higher ranks require a legal response for every piece available at the
same exact parent state. Search work limits and candidate membership have
separate meanings from exhaustive negatives and closure.


For packed two-piece search, follow [RANK-TWO-SEARCH.md](RANK-TWO-SEARCH.md).
Bind cell filters to the actual starting board domain. Group by full state,
replay both legal draws, and independently admit every new source. Report
the complete queried domain and the independent carrier differential before
interpreting any fixed-cut result. Preserve explicit first-piece coverage
and check continuation at exact exhausted endpoints.


For hybrid two-bag entry, follow
[HYBRID-TWO-BAG-ENTRY.md](HYBRID-TWO-BAG-ENTRY.md). Select opening components
only on the observed first draw. Bind the complete first boundary atlas to
the exact checked continuation starts. Recheck any replacement program,
compare both directions of the frontier and edge differences, and keep
detached UNKNOWN outcomes as historical queries.


For terminal move sharing, follow
[TERMINAL-FRONTIER-FOLD.md](TERMINAL-FRONTIER-FOLD.md). Freeze the complete
reachable requests, preserve all preceding actions and moves outside the
chosen rows, and recheck every changed graph. Measure both the exact
distinct frontier and the ordered-pair coverage of checked continuations.
Keep unresolved roots distinct from game-loss or safe-closure conclusions.


For indexed renewal suffix repair, follow
[RENEWAL-SUFFIX.md](RENEWAL-SUFFIX.md). Bind one exact target and all availability
phases to each bank. Keep whole-order replay of selected repairs and retain all
fallbacks and UNKNOWNs. Scope any closure exclusion to the checked option menu
and tie each retained exit to an exact replayed endpoint.


For phase-eight pair indexing and counterstrategy checks, follow
[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md). Keep the exact cell
domain and target receipt bound to the pair bank. Verify fixed-prefix
counters with all actual replies independently of inverse-table misses.
Preserve the precise distinction between a fixed-prefix exclusion and
a general game-loss claim.


For reflected phase-six continuation work, follow
[REFLECTED-RENEWAL.md](REFLECTED-RENEWAL.md). Independently check each
enlarged-target continuation and any lazily projected candidate in
compiled Bend. Keep full-word state and rank checks on every lookup,
charge imported rows against the existing cap, and rerun tail
counters after any target enlargement. A previous counter that
disappears needs new exact replay before it can support exclusion.


For counter-guided fifth-move repairs, follow
[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md). Freeze exact four-drop
histories and verify every continuation against the complete remaining
bag. For an obstruction, enumerate every fifth move and independently
replay the named sixth draw and every final reply into the exact target.
Bind all reused obstructions to their actual prefix states. If a
repair changes the fifth decision, recheck every whole-bag order
and preserve already covered orders and earlier decisions.


For fourth-placement changes, follow
[FOURTH-MOVE-RENEWAL.md](FOURTH-MOVE-RENEWAL.md). Bind the shortened
history to its checked origin and require all 24 remaining orders.
Keep exact SQL comparison on filter hits. Compare superseding programs
order by order with the latest checked variants.


For early renewal repairs, follow [EARLY-RENEWAL.md](EARLY-RENEWAL.md).
Freeze the complete prefix domain for the tested entry policy, preserve
the earlier moves, and replay every order using a replacement into the
exact target. Compare against the latest checked baseline at each root.


For phase-six bank reuse, follow [BRIDGED-RENEWAL.md](BRIDGED-RENEWAL.md).
Bind imported suffixes to the exact target phase and independently
check every new continuation. When replacing a selected first-draw
branch, replay the complete component and recompute the weighted
frontier while preserving all other programs and edges.


For weighted third-bag coverage, follow [WEIGHTED-THIRD.md](WEIGHTED-THIRD.md).
Freeze exact incoming counts, verify every reflected continuation, and
check final-move changes against both complete destinations. Rebuild
the weighted frontier and preserve all covered pairs.


When composing checked horizons, follow [WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md).
Bind exact incoming weights to accepted programs and compare a graph
tally with independent replay before multiplying their counts.
Count a full next bag only at roots with an accepted continuation.


For five-phase renewal, follow [FIVE-PHASE-RETURN.md](FIVE-PHASE-RETURN.md).
Check exact exhausted terminal words, preserve earlier covered orders,
and compute closure over complete checked program alternatives.


For exact empty-board search, follow [EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md).
Use the complete packed-row carrier and exact child layers. Require an
independent inverse enumeration for exclusions and compiled Bend
acceptance for positive witnesses. Keep empty-board impossibility
separate from general survival.


For small-board exact renewal, follow [PHASE-ZERO-TARGET.md](PHASE-ZERO-TARGET.md).
Bind the target and the monotone occupied-cell budget to every layer.
Differentiate completed layers from capped or omitted dependencies, and
replay any first-piece branch graft as a full bag.


For full-height return exclusions, follow
[PHASE-ZERO-HIGH-RETURN.md](PHASE-ZERO-HIGH-RETURN.md). Apply occupancy
and bag conservation before reusing lower inverse layers. Bind each fixed draw
prefix to a complete suffix layer, then independently replay any counterprefix
against every placement. State the exact target family when lifting a one-bag
obstruction to repeated bag boundaries.

When reversing from a known source board over a fixed number of bags, use
cell conservation to bound deleted source rows. Verify retention of each
surviving source row in order at the bottom of the descendant. Apply this at
every layer only when the source and elapsed placement count are fixed. Keep
the filtered recurrence scoped to states reachable from that source.
[PHASE-SIX-FULL-PREDECESSOR.md](PHASE-SIX-FULL-PREDECESSOR.md)

For compact bag handoffs, follow [COMPACT-PHASE-ZERO.md](COMPACT-PHASE-ZERO.md).
Bind every exact leaf to its checked continuation and validate the
weighted endpoint histogram before expanding a frontier. Require
complete alternatives in each round of the closure check.


For bounded opening-tail redirection, follow [SHARED-THIRD.md](SHARED-THIRD.md).
Keep the fixed prefix and verify each redirected order against its old
destination or a complete checked handoff. Bind the revised opening
weights to the unchanged continuation programs before reporting coverage.
