# Low-level Rust decisions

Use this reference when a style or API change touches representation, arithmetic, unsafe storage,
or shared state. Read the affected code and callers; obtain project-specific bounds, encodings,
and semantic contracts from the host [AGENTS.md](../../../../AGENTS.md).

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

This illustrates a conversion decision, not a standalone program or a reason to rewrite every
proven cast. Judge any replacement against the existing behavior and relevant cost contract.

## Storage, allocation, and unsafe boundaries

- Keep capacity distinct from initialized length. Audit which elements can be read or dropped,
  including partially initialized error or unwind paths.
- For raw memory operations, establish allocation size/alignment, pointer validity/provenance,
  initialized values, aliasing and overlap conditions, ownership transfer, and drop behavior.
  Document unsafe caller obligations; safe wrappers must establish their preconditions themselves.
- Prefer an equivalent safe operation when it preserves required behavior and cost. Do not
  introduce unsafe code for an assumed codegen benefit, or remove established unsafe code solely
  for appearance; examine and validate the replacement's actual contract.
- If a large fixed-size value must be constructed off-stack, an eventual heap allocation does not
  establish that property. Check the construction path and actual field layout. Specialized
  initialization must be valid for every field and behave equivalently to ordinary construction.
- Borrowing a value for inspection and copying it for an independent successor serve different
  purposes. Preserve required value semantics; replacing copies with shared mutable state changes
  aliasing, ownership, and potentially algorithm behavior.

## Features, concurrency, and representation compatibility

- Guard platform-specific definitions appropriately. Check affected branches on available supported
  targets and disclose untested ones. A local build does not validate an unavailable platform.
- Derive synchronization changes from ownership, lifetime, publication, and happens-before
  requirements. Atomic ordering and lock boundaries are correctness decisions; do not weaken them
  for cleaner syntax or an assumed speedup.
- Packed layouts, bit order, numeric identifiers, and serializations may be persistence contracts.
  Inspect producer/consumer code before changing them and provide the host's required compatibility
  handling. Round trips and stable identifier/order checks catch different regressions.

## Choose evidence for the changed contract

| Change | Useful verification |
|---|---|
| Narrowing or range assumptions | Boundary and invalid-input cases; compile-fail cases for static bounds |
| Bitwise or unrolled kernel | Independent reference over exhaustive small domains or reproducible representative inputs |
| Fixed-capacity initialization | Ordinary-construction equivalence, capacity edges, and initialization/drop behavior |
| Public const-generic or macro API | Positive use cases, invalid instantiations, and generated API behavior |
| Platform or synchronization boundary | Affected target/feature checks and relevant ownership or ordering tests |
| Persisted representation | Round trips, domain boundaries, identifier ordering, and compatibility checks |

Keep expensive sweeps separate from fast unit tests. Use the performance workflow for measurement
and the proof workflow when the task requires a general correctness argument; sampled tests alone
do not prove an invariant over an unbounded domain.
