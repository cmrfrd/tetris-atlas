# Optimization methods for Rust systems

Use the sections relevant to the observed cost. These are mechanisms and candidates to investigate,
not promised speedups. Read the host repository's `AGENTS.md` for actual hotspots, workloads,
semantic contracts, and required checks. Keep the comparison gates in [the skill](../SKILL.md);
use [measurement](measurement.md) for the timing and profiling protocol.

For concrete examples of the experiment loop, jump to
[worked investigations](#worked-investigations). They illustrate decisions, not measured results
or mandatory optimizations.

## Choose a method

Estimate how much total work the suspected cost represents. Removing a small fraction of runtime
cannot produce a large end-to-end benefit by itself; reducing future work can change that bound.
Separate cost per item or expansion from items or expansions required for the same outcome.

| Observed cost | First investigation | Relevant section |
|---|---|---|
| Repeated equivalent states or selection work | Sound deduplication, memoization, bounded top-K | [Eliminate work](#eliminate-work) |
| Repeated scans or arithmetic on unchanged data | Hoisting, shared intermediates, exact feature updates | [Reuse computations](#reuse-computations) |
| Copies, pointer chasing, table misses, large frontier | Compact records, locality, width transitions | [Representation and working sets](#representation-and-working-sets) |
| Allocation, clearing, or construction in a hot loop | Reused storage, bounded capacity, initialization strategy | [Storage and initialization](#storage-and-initialization) |
| Small fixed bit domains or expensive generic construction | Word operations, bounded tables, guarded specialization | [Bitwise kernels and specialization](#bitwise-kernels-and-specialization) |
| Call overhead or instruction-cache pressure | Dispatch, selective inlining, unrolling, vectorization | [Generated code](#generated-code) |
| Throughput stops scaling or tail latency grows | Coordination, batching, sharding, worker count | [Parallel work](#parallel-work) |

## Audit repeated work in hot paths

Use the relevant rows when selecting a candidate in a measured hot path. Establish the concrete
operation and its frequency before rewriting it; source syntax alone does not reveal its cost.
Copies can provide independent snapshots, collections can enable batching, and initialization can
establish safety. Preserve those purposes when testing an alternative.

| Operation | Establish the actual cost | Candidate and contract to preserve |
|---|---|---|
| Copies and clones | Inspect the concrete type, bytes moved, call frequency and generated code. [Clone](https://doc.rust-lang.org/std/clone/trait.Clone.html) can run type-specific code; a large `Copy` value may also require data movement. | Borrow, carry a stable identifier or copy only needed fields where valid. Preserve independent snapshots, lifetimes, ownership and later payload-access costs. |
| Reference counting | Count handle clones/drops and inspect contention in the relevant phase. An [Arc](https://doc.rust-lang.org/std/sync/struct.Arc.html#cloning-references) clone shares the allocation while updating its reference count; an allocation probe alone misses that work. | Reuse a handle at its valid scope or borrow within an established lifetime. Preserve shared ownership, cross-thread requirements and when the last owner releases resources. |
| Temporary collections | Measure allocation/growth, materialization and repeated traversal. Inspect consumers to establish why the intermediate exists. | Compare reused capacity or direct/streaming consumption. Preserve traversal order, evaluation count and side-effect order, observable drop timing, ownership and error behavior; retain useful batching or repeated access. |
| Hashing and key construction | Inspect key size/construction, hash/probe frequency and redundant lookups relative to useful work. | Avoid duplicate lookups or repeated key construction within a valid scope. Preserve complete key identity, hash/equality requirements, collision handling and invalidation semantics. |
| Clearing and initialization | Measure elements/bytes touched and destruction work; separate first construction from steady reuse. | Reuse storage or reset only the required logical state where valid. Preserve initialized-length bounds, drop/unwind behavior and complete input/output restoration. Skipping required initialization is not a valid optimization. |
| Formatting and logging | Check whether argument construction, formatting, allocation or emission actually occurs under the measured log configuration. | Hoist invariant formatting or avoid eager message construction when unused. Preserve required events, diagnostic context and side effects; verify behavior with relevant logging settings. |

1. **Locate and count:** confirm the operation executes in the measured phase, including its
   frequency per completed item. Check callers and distinguish setup excluded from kernel timing.
2. **Attribute cost:** use suitable profiles, allocation/byte counts or [generated code](#generated-code).
   A type can be cheap to copy, or the compiler may eliminate the apparent work. Zero allocations
   does not establish zero copying, hashing or reference-count traffic. Record diagnostic overhead.
3. **Test one equivalent alternative:** use the existing contract to decide which work is necessary.
   Account for shifted costs such as retained capacity, indirection, longer lifetimes or additional
   synchronization. Keep the original when the cost is unsubstantiated or the alternative loses.
4. **Verify and measure:** test outputs and affected ownership/drop/error/reset boundaries, then compare
   native local and full-workload cost with realistic reuse and relevant inputs. Adopt only when
   the required behavior and performance/resource decision pass. This audit supplies hypotheses,
   not blanket bans on clones, reference counting, collections, iterators or logging.

## Eliminate work

**Selection.** When only the best `W` of `N` candidates are needed, compare a bounded heap, a short
ordered buffer, and buffered partitioning against sorting all candidates. For positive widths,
a bounded heap offers roughly `N log(1 + W)` comparison work. Partitioning then ordering retained
items has different scratch-memory and data-movement costs. A short ordered
buffer can win at small widths despite its worse asymptotic bound. Compare actual width, depth,
acceptance rate, record size, and equal-key distributions rather than complexity notation alone.

For a drop-in replacement, preserve the incumbent comparator and equal-ranked retention behavior.
For example, a comparator may order floating score then depth while carrying an action as payload.
Enumeration, heap replacement, or unstable partitioning can select a different action among ties;
adding a new tie key is an algorithm change. Compare retained results and selected decisions with
an independent selector. For an explicitly authorized tie/heuristic change, validate legal results
and the agreed quality/cost tradeoff; identical trajectories are not that changed contract.

**Caching and exact deduplication.** Memoize expensive pure results only when repeated inputs
amortize lookup, retention, and invalidation costs. A pure statistic can use only its actual data
and configuration inputs. Complete future-state identity may additionally depend on remaining
input, RNG state, horizon, history, or path cost. Derive the key from those dependencies rather
than reusing an existing convenient hash. Bound the cache and compare hit/miss/lookup cost,
retained memory, and whole-workload cost.

Hash equality is not state equality. Preserve whole-key correlation and resolve collisions with
exact keys or an equivalent exact representation. A Bloom positive does not establish that a
state was processed completely; independently matching fields can describe combinations never
stored together. A lossy hint may guide an approximate algorithm, but cannot silently replace an
exact-membership requirement. Include collision, invalidation, and negative cases in verification.

**Pruning.** Skip work under a justified bound, dominance relation, or equivalence for the same
future problem. Heuristic pruning can help bounded search while changing its answers or quality.
Unexplored items and capacity exhaustion remain unresolved unless a separate argument proves
otherwise. Preserve the branch obligations and completeness claims defined by the host contract.
Track changed expansion counts alongside completed work and outcomes. A smaller frontier alone
establishes neither a faster algorithm nor a stronger result.

## Reuse computations

**Hoist immutable work.** Compute configuration metadata once at its valid scope, input-only data
once per input, and parent-only data once per parent. Share compatible intermediate calculations
instead of rescanning the same records independently for each metric. Fuse passes when they read
the same data and preserve evaluation and side-effect semantics. Compact lookup tables can replace
repeated arithmetic with reusable counts, offsets, factors, or bit descriptions. Enlarging a table
can lose once lookup traffic, construction cost, or working-set size dominates.

**Choose when to precompute.** For small immutable tables with bounded inputs known at compilation,
use `const fn` in a `const` or `static` initializer to generate entries at compile time. A `const fn`
called outside a const context is not guaranteed compile-time evaluation. For runtime-dependent
tables, choose startup construction or lazy initialization according to use frequency, accounting
for first-use latency and synchronization costs. Retain runtime calculation when low reuse or
lookup traffic makes a table unattractive. Choose storage deliberately: a `const` value does not
guarantee one shared allocation; an immutable `static` provides shared storage. Verify entries
against an independent calculation, exhaustively for small domains, preserving bounds, invalid-input
and rounding behavior. Compare construction, first use and steady queries, cache/table footprint,
binary size, build time and compiler resource use. Moving generation into compilation does not
remove lookup or retained-data costs. See Rust's [constant evaluation](https://doc.rust-lang.org/reference/const_eval.html)
and [constant/static storage distinction](https://doc.rust-lang.org/reference/items/static-items.html).

**Incremental features.** Where repeated aggregate scans dominate, carry the minimum reusable
features or derive exact deltas. Include feature maintenance, state copying, and invalidation cost
in the candidate. Updating one record can affect neighboring metrics; compaction, sorting, global
shifts, normalization, resets, and schema/configuration changes can affect an entire dataset.
Apply the exact wider delta or invalidate/recompute the affected features. Updating only the
explicitly edited records is insufficient if the transformation changes their context.

Compare incremental results with full recomputation across ordinary updates and each invalidation
boundary. For semantics-preserving floating-point kernels, preserve the required rounding and
addition order. Reassociated sums, changed table decomposition, quantization, or fused operations
can change rankings even when numeric values look close. An intentional scoring change needs a
separately agreed quality contract.

Measure isolated computation and the full operation with realistic reuse rates. A scan removed
from one function may simply have moved into every child constructor or cache-key calculation.

## Representation and working sets

**Store what the hot operation reads.** Contiguous records and compact indices can avoid pointer
chasing and move fewer bytes through heaps, queues, and scans. Consider separating frequently read
ranking fields from cold provenance/history, or retaining indices into an arena instead of copying
large payloads on every swap. Compare array-of-structs with separate arrays only when access
patterns justify it: splitting fields can add gathers and complicate updates. Defer payload
construction only if generation/scoring does not already require that payload.

Narrow indices and counts only after establishing bounds, including sentinel values. Use actual
`size_of`, alignment, retained capacity, and element count; adding bit widths ignores padding.
Packed records may require more extraction or unaligned access. Smaller records are candidates,
not automatic wins. If narrowing or quantizing a ranking key, verify range, overflow, sentinel and
non-finite handling, comparison order, and newly introduced ties. An approximate value is not an
exact replacement merely because it fits in fewer bytes.

**Test representation cliffs.** Dense identifiers in a nonempty range of `count` values must represent
`count - 1`; test the last fitting count and the next count at each integer-width transition.
A packed bit width differs from native integer storage and from a containing record's size.
Changed identifier ordering or wire layout needs explicit compatibility handling even if new-codec
round trips succeed. Preserve raw logical inputs when measuring encoders/decoders so a changed
ordering cannot quietly substitute easier cases.

Vary relevant dimensions, density, frontier/table size, and input distributions across crossover
points. Measure a small hot working set and representative larger sets. Report retained data,
temporary scratch, and code/table bytes separately from process memory and timing.

## Storage and initialization

**Reuse existing capacity.** Move predictable allocations and setup out of repeated calls; clear
logical lengths and reuse scratch/output storage when semantics permit. Avoid an intermediate
collection whose only consumer can stream, but retain it when it enables repeated access,
ownership, or a better batch algorithm. Reserving excessive capacity trades reallocations for
retained memory. Inline storage increases containing-object size and copying cost even when
there is no heap allocation.

Fixed capacity can remove growth and allocation but introduces a resource bound. Inspect whether
full capacity means expected refusal, truncation, retry, or algorithm exhaustion before replacing
a dynamic container. Do not silently omit required work or reinterpret a resource limit as a
semantic result. Keep independent snapshots when later mutation must not affect retained states.

**Initialize where the value lives.** For large fixed-size values, an eventual heap allocation does
not guarantee absence of a large temporary stack value. Use a construction approach that meets
the actual placement requirement. Specialized zeroed initialization is valid only when every
field and the type's invariants admit it; copying the pattern to arbitrary types is unsound.
Track initialized length, reads, drops, alignment, ownership, and error/unwind paths. Prefer an
equivalent safe construction when it meets the same requirements and cost.

Measure construction, first use, and steady reuse separately, including allocation calls/bytes,
retained capacity, and temporary peaks. More worker-local scratch can remove contention while
multiplying memory by worker count. Change allocator only when remaining allocator cost is
shown, keeping its throughput, retention, and fragmentation effects independently identifiable.

## Bitwise kernels and specialization

**Exploit a proven bounded domain.** Fixed-size bitsets can replace element-by-element loops with
whole-word intersections, popcounts, shifts, masks, and compact state transitions. Compare a
proposed bit trick with a simple independent element-based implementation over boundary masks and
representative inputs. Preserve active-bit/storage distinctions, shift widths, overflow rules,
invalid-input behavior, and the ordering of observable transitions. Branchless code may perform
more work or loads than a predictable branch; test sparse and dense/boundary cases. Neither unsafe
memory operations nor SIMD are prerequisites for exploring this space.

**Specialize only where established.** An arithmetic formula or bounded table can replace a
more general traversal for an exact supported domain. It is not automatically valid for nearby
sizes or configurations. State the specialization predicate, retain the general implementation
elsewhere, and test just inside/outside the boundary. For reversible representations, check
admission/rejection, counts, both round-trip directions, and any ordering requirement.

Const generics can move work into compilation rather than eliminate it. Generic-const bounds or
associated constants may force construction before a caller's branch selects the specialized
path. Guard expensive construction at its definition as well as selecting the right query path;
verify unsupported/specialized cases do not accidentally instantiate the expensive fallback.
Measure cold/incremental build cost and compiler resource use as relevant, plus retained tables
and query cost. A zero-sized public handle can still refer to large tables and expensive generation.

## Generated code

**Expose useful information to the compiler.** Concrete callback types and const parameters can
enable inlining, constant propagation, bounds elimination, and specialized loops. Dynamic dispatch
can instead reduce duplicated code and compilation. Choose at the actual hot boundary; generic
fan-out across dimensions/callbacks can inflate code and pressure instruction caches.

**Use assembly to test a cause.** Inspect the concrete monomorphized optimized caller under matching
compiler, target, features, and profile flags. Inlining can move the relevant instructions into
the caller; a generic source function or a diagnostic out-of-line symbol may not represent the
executed path. Check feature forwarding before assuming dependencies share the diagnostic mode.

On supported hosts, `cargo-show-asm` supplies `cargo asm` for assembly and LLVM IR. Inspect installed
help first; do not assume the older `cargo-asm` package has the same options. Select the actual
binary/benchmark caller and its production profile, target and features. For example, after
discovering the benchmark package and target as in the measurement guide:

```bash
: "${RUST_BENCH_PACKAGE:?Set the inspected package}"
: "${RUST_BENCH_TARGET:?Set the inspected benchmark target}"
cargo asm --help
# List emitted items in the concrete caller; add the measured target/features/flags.
cargo asm --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" --profile bench
# Set this from the listing, including the relevant monomorphization/caller.
: "${RUST_ASM_SYMBOL:?Set the listed concrete symbol}"
cargo asm --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" \
  --profile bench --rust "$RUST_ASM_SYMBOL"
cargo asm --locked -p "$RUST_BENCH_PACKAGE" --bench "$RUST_BENCH_TARGET" \
  --profile bench --llvm "$RUST_ASM_SYMBOL"
```

Use the same selection/settings for both revisions and preserve their output. A diagnostic
no-inline or frame-pointer build may expose a function but changes code generation; confirm the
cause on the intended production path. If the tool is unavailable, use an existing permitted
disassembler/compiler-output workflow or report the gap; this is not permission to install tools.

Look for repeated loads/stores or calls, duplicated bounds/error branches, materialized copies,
long dependency chains, and register spills. Connect each observation to a source-level cause:
aliasing may prevent load reuse, excessive live state can spill, and dependent operations may
serialize an otherwise short loop. A candidate can shorten that dependency path or reduce live
data while increasing instruction count. Preserve required checks and semantics; do not remove a
branch merely because it exists. Compare the production path as well as diagnostic views, then
measure the affected work. Static instruction counts alone establish neither cache misses nor speed.

**Tune shape, not appearances.** Unrolling fixed small loops may remove branches and expose
constants; larger unrolled loops duplicate instructions and live temporaries. A branchless rewrite
or iterator chain is not intrinsically cheaper. Check generated code for the expected mechanism,
then measure runtime and code-size/compile-time costs across configurations. LTO, codegen units,
optimization level, panic behavior, and target-CPU settings are separate variables; record their
changes rather than attributing a mixed experiment solely to the algorithm.

**Consider profile-guided optimization conditionally.** When code layout, inlining, or branch
prediction remains a demonstrated cost, PGO can give the compiler workload-specific execution
frequencies. Train on representative inputs and preserve separate held-out confirmation cases;
a narrow training profile can regress other regimes. Keep code, compiler, features, and profile
identity aligned, and inspect profile-use diagnostics. Compare the rebuilt optimized artifact
against the ordinary optimized baseline, not the instrumented training binary. Include training
and build costs where relevant. Tool setup and build-configuration changes remain within the host
task's scope; PGO is an experiment, not a default requirement.

**Vectorize suitable work.** Start with independent contiguous operations and compiler-generated
vectorization. Check remainders, alignment assumptions, aliasing, integer overflow, and floating
reduction order. Explicit intrinsics need verified instruction availability and a guarded portable
path; target architecture alone may not establish every optional instruction. Avoid adding a
crate, unsafe block, or global CPU flag merely to follow an example. A small scalar bit kernel
may already map efficiently to native instructions; wider vectors can add setup and data movement.

## Parallel work

**Reduce coordination.** Inspect actual lock/atomic/queue traffic before adding workers. Batch
small work, reuse worker-local scratch, shorten critical sections, and consider exact sharding
where it preserves ownership and ordering. Include useful processing, copying, and deduplication
in the comparison; a queue-only improvement can lose in the surrounding operation.

Independent hot counters can contend when they occupy the same coherence unit. Per-worker counters
with an appropriate merge point or target-appropriate padding are candidates; padding also enlarges
the working set. Distinguish false sharing from true contention on the same data. Atomic ordering
and publication rules need a synchronization argument; weaker ordering does not eliminate
contended updates. Progress counters and a drained queue do not establish completion while work
is unknown or in flight.

Sweep relevant batch sizes and worker counts, including a sequential control. Measure completed
work, throughput, tail latency, queue growth, and memory together. More concurrency can
oversubscribe cores, increase contention, or multiply stack/scratch costs. Initialize-once pools
such as Rayon's global pool take settings at creation; use a fresh process or a deliberately owned
pool when varying them, rather than relabeling an already-initialized pool.

Physical cores, SMT siblings, and heterogeneous core classes provide different resources. Extra
SMT workers share execution/cache capacity; a hybrid-core mix can change both throughput and tail
behavior. Test relevant concurrency levels rather than treating logical CPU count as uniform
capacity. Working-set growth and memory-bandwidth saturation can limit scaling without lock
contention. Keep topology, quotas, and process-local placement conditions explicit across variants.

On NUMA hosts, allocation/first-touch policy can place pages near one worker while another reads
them remotely. For a relevant large working set, compare node-local partitioning and initialization
or an authorized process-local CPU/memory policy with the ordinary deployment configuration.
Respect the actual OS placement policy; first touch is not a universal placement guarantee.
Inspect available placement/remote-traffic evidence and compare matched completed work, bandwidth,
latency, and memory costs. Moving threads alone may leave their data remote; indiscriminate
padding or replication may make the footprint worse. Do not alter machine-wide policy to create
a favorable result.

For persistent backends, batching must preserve the actual transaction, durable-state ordering,
and recovery contract. Grouping or delaying writes must not report completion before required
data is recoverable. Test restart/failure boundaries when that contract changes; improved write
throughput alone is insufficient evidence.

## Worked investigations

Use the same loop for each case: **observe → hypothesize → change one cause → verify → measure →
retain/reject → observe again**. These examples contain no claimed measurements. Select only the
steps relevant to the mechanism; unavailable counters need not block a sound native comparison.

### Reuse scratch storage without retaining too much

1. **Observe:** an allocation trace attributes repeated vector construction to a frequently called
   transform. Native timing shows that transform matters to total task cost. Distinguish allocation
   traffic from live retained memory before assuming the allocator is the bottleneck.
2. **Hypothesize:** reusing one caller-owned buffer removes growth/allocation calls while preserving
   the complete output. Expect higher retained capacity; worker-local buffers multiply that cost.
3. **Change:** add/reuse scratch at its valid ownership scope, clear its logical contents between
   calls, and keep the baseline algorithm. Avoid combining this with a new allocator or record layout.
4. **Verify:** compare full outputs with the original for empty, ordinary, maximum and alternating
   large/small inputs. Retained results must not alias later scratch mutations. Check failure and
   drop behavior, capacity exhaustion, and whether constructor placement changes stack use.
5. **Measure:** compare native full-operation cost, construction/first-use and steady reuse; use
   separate allocation instrumentation for call counts/bytes and temporary/retained peaks. Include
   realistic worker counts and reuse rates. A reused-storage kernel alone cannot establish a win
   for callers that still construct scratch on every invocation.
6. **Decide and repeat:** retain only if task cost improves within the memory budget. Reject or
   bound retention if rare large inputs leave excessive capacity or low reuse loses. Reprofile the
   retained version: allocation may disappear while copying or initialization becomes the next cause.

### Separate hot fields from cold payloads

1. **Observe:** a scan/ranking path moves large records but reads only a few fields. Confirm actual
   sizes/alignment and access patterns; CPU profiles and working-set sweeps are useful even without
   cache counters. A high cache-miss count alone does not establish which layout will help.
2. **Hypothesize:** keeping hot fields and stable payload indices contiguous reduces bytes moved
   during scans/swaps. Expect an extra dependent lookup when the payload is needed.
3. **Change:** split only the demonstrated hot/cold boundary, preserving comparator and identity
   semantics. Keep algorithm, allocation policy and tie handling unchanged for attribution.
4. **Verify:** compare selected identities and full reconstructed outputs, not merely scores.
   Exercise ties, updates, index-width limits, payload lifetimes and any persisted representation.
5. **Measure:** sweep realistic record counts across small and larger working sets, with the
   observed payload-access mix. Compare both the scan and the complete operation, plus retained
   bytes and reconstruction/copy costs. Supported counters can test the traffic hypothesis;
   matched native timing and layout evidence support a narrower claim if counters are unavailable.
6. **Decide and repeat:** reject a scan-only win if downstream gathers dominate. If retained,
   reprofile before changing index width or choosing a different selection algorithm; those are
   separate hypotheses with their own correctness and crossover tests.

### Compare scalar, unrolled and vectorized loops

1. **Observe:** an optimized profile identifies a significant loop. Inspect its actual concrete
   caller's assembly/IR under the measured settings; determine whether branches, dependent loads,
   arithmetic chains or spills offer a plausible source-level cause.
2. **Hypothesize:** limited unrolling or independent lanes may expose parallel work. Expect more
   live state/code; SIMD can add setup, remainder handling and instruction-availability constraints.
3. **Change:** compare the original scalar loop, a limited unrolled variant, and a vectorization
   candidate independently before combining them. Start with compiler vectorization of suitable
   contiguous work; do not add global CPU flags or unsafe intrinsics just to force a result.
4. **Verify:** check against a simple scalar reference at zero, short, lane-boundary and remainder
   lengths; include alignment and overflow edges. Preserve the actual integer/float contract.
   Reassociated floating reductions may change decisions even when their values are close.
   Test supported target-specific paths and the portable fallback where available.
5. **Measure:** confirm that the intended production path actually uses each variant. Compare
   small/large representative inputs, native kernel and task cost, code size and relevant build
   cost. Examine branch behavior, dependency chains or spills where evidence is available; fewer
   assembly instructions or more vector instructions alone is not a speedup.
6. **Decide and repeat:** reject a variant that wins only on a favorable length or diagnostic build
   while regressing required regimes. Retain a justified specialization with its domain/fallback,
   then reprofile the full workload rather than extending unrolling indefinitely.

## Decide from total cost

For each candidate, state the mechanism, domain of validity, changed semantics if any, and expected
secondary costs before implementation. Compare matched completed workloads and meaningful crossover
cases. Keep exact kernel equivalence separate from authorized algorithm/quality tradeoffs. Retain
the incumbent when the relevant result is unsupported, even if a local operation count or favorable
single-case timing looks better. Record rejected methods so future work can reuse the evidence.

## Tool reference

- [cargo-show-asm usage, target selection, assembly and LLVM IR](https://github.com/pacak/cargo-show-asm). Inspect the installed version's help before adapting commands.
