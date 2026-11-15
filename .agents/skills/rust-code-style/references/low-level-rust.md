# Low-level Rust decisions

Use this reference when a style or API change touches representation, arithmetic, unsafe storage,
or shared state. Obtain actual bounds, encodings, and contracts from the affected code, callers,
manifests, and crate/local documentation. Follow the host [AGENTS.md](../../../../AGENTS.md) for
shared policy and required checks.

## Casts, arithmetic, and bounds

1. Identify the valid input domain and meaning of overflow or an out-of-range value. Distinguish
   logical data, allocated/backing storage, reserved values, and terminal/sentinel representations.
2. Use lossless conversions where possible. At a fallible boundary, use checked conversion or
   arithmetic and propagate failure. Preserve intentional modulo arithmetic explicitly; use
   saturation only when clamping is the intended meaning.
3. For a proven bounded cast, keep the range argument close to the operation or the constructor/type
   bound establishing it. A scoped lint exception may express intent without a redundant runtime
   check, when host policy permits. Recheck the argument as generic parameters or widths change.
4. Verify relevant boundary values, shift widths, capacity edges, and invalid parameters. Generic
   bounds must hold at instantiation sites; runtime-unreachable branches may still be visited by
   const evaluation or macro-expanded lint analysis.

A lossless widening and a checked external conversion have different contracts:

```rust
let wide = u64::from(mask);             // mask: u32; every value fits
let width = u8::try_from(requested)?;    // requested: usize; failure is recoverable
```

## Storage, allocation, and unsafe boundaries

- Keep capacity distinct from initialized length. Audit which elements can be read or dropped,
  including partially initialized error or unwind paths. Update length/ownership bookkeeping so
  unwinding cannot read, drop, or expose uninitialized or already-moved values.
- For raw memory operations, establish allocation size/alignment, pointer validity/provenance,
  initialized values, aliasing and overlap conditions, ownership transfer, and drop behavior.
  Document unsafe caller obligations; safe wrappers must establish their preconditions themselves.
- Prefer an equivalent safe operation when it preserves required behavior and cost. Do not
  introduce unsafe code for an assumed codegen benefit, or remove established unsafe code solely
  for appearance; examine and validate the replacement's actual contract.
- If a large fixed-size value must be constructed off-stack, an eventual heap allocation does not
  establish that property. Check the construction path and actual field layout. Specialized
  initialization must be valid for every field and preserve the logical constructor invariants.
  For zeroed allocation, establish that each field admits the all-zero representation before
  `assume_init`; do not infer this from size or from successful execution. Re-audit when fields,
  types, or generic bounds change. Ordinary-construction equivalence tests provide additional
  behavioral evidence, not a substitute for the validity argument.
- Treat callbacks and user-provided trait methods as potential panic points. Before invoking them,
  preserve the invariants needed by unwinding and subsequent safe use, or arrange a cleanup guard.
  A failed operation may leave logical work incomplete if its contract permits that; memory safety
  must still hold. Audit partial progress as well as the successful final state.
- Borrowing a value for inspection and copying it for an independent successor serve different
  purposes. Preserve required value semantics; replacing copies with shared mutable state changes
  aliasing, ownership, and potentially algorithm behavior.

## Code-generation changes

- Treat inlining, unrolling, alignment, and specialization as implementation choices with costs.
  Additional code size, monomorphizations, padding, or stricter alignment can outweigh removed work.
  Preserve the host's profiling/inlining controls and verify feature forwarding when relevant.
- Inspect a concrete optimized caller under the intended toolchain, target, features, and profile
  when a rewrite relies on a specific code-generation property. Similar source or assembly alone
  does not establish a measured speedup.
- For layout changes, recheck size/alignment and any pointer, ABI, or persisted-format assumptions.
  Choose debug/release correctness checks when arithmetic, assertions, or optimization-sensitive
  behavior is involved.

## Features, concurrency, and representation compatibility

- Guard platform-specific definitions appropriately. Check affected branches on available supported
  targets and disclose untested ones. A local build does not validate an unavailable platform.
- Derive synchronization changes from ownership, lifetime, publication, and happens-before
  requirements. Atomic ordering and lock boundaries are correctness decisions; do not weaken them
  for cleaner syntax or an assumed speedup.
- Audit manual `Send`/`Sync` implementations and whether exposed guards can safely move between
  threads or be shared, under the required generic bounds. Check lock acquisition order,
  reentrancy, and guard release on normal and unwind paths.
- Packed layouts, bit order, numeric identifiers, and serializations may be persistence contracts.
  Inspect producer/consumer code before changing them and provide the host's required compatibility
  handling. Round trips and stable identifier/order checks catch different regressions.

## Choose evidence for the changed contract

| Change | Useful verification |
|---|---|
| Narrowing or range assumptions | Boundary and invalid-input cases; compile-fail cases for static bounds |
| Bitwise or unrolled kernel | Independent reference over exhaustive small domains or reproducible representative inputs |
| Fixed-capacity initialization | Field-validity argument, ordinary-construction equivalence, capacity edges, and initialization/drop behavior |
| Mutation around callbacks or trait methods | Relevant deliberately panicking cases; valid state and drop behavior after partial progress |
| Inlining, unrolling, specialization, or layout | Relevant optimized callers, layout assertions where contractual, and measured cost comparisons |
| Public const-generic or macro API | Positive use cases, invalid instantiations, and generated API behavior |
| Platform or synchronization boundary | Affected target/feature checks and relevant ownership or ordering tests |
| Persisted representation | Round trips, domain boundaries, identifier ordering, and compatibility checks |

Keep expensive sweeps separate from fast unit tests.

For changed unsafe storage paths, use targeted Miri checks when supported by the toolchain and
dependencies; disclose unsupported paths. Passing tests or Miri exercises particular executions
and does not establish soundness for every valid input or generic instantiation.

## Official references

- [`MaybeUninit` initialization requirements](https://doc.rust-lang.org/std/mem/union.MaybeUninit.html#initialization-invariant): valid representations, partial initialization, and `assume_init`.
- [Unwind safety](https://doc.rust-lang.org/nomicon/exception-safety.html): keeping unsafe abstractions safe across panics.
- [`Send` and `Sync`](https://doc.rust-lang.org/nomicon/send-and-sync.html): thread-safety contracts and automatic implementations.
- [Inlining attributes](https://doc.rust-lang.org/reference/attributes/codegen.html#the-inline-attribute): hints, compiler choices, and tradeoffs.
- [Miri](https://github.com/rust-lang/miri): supported checks, execution requirements, and limitations.
