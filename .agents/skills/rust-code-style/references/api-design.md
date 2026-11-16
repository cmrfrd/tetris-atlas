# API design decisions

Use this reference when changing signatures, public types, constructors, or module boundaries.
Read callers first; preserve existing contracts unless their revision is part of the task.

## Ownership and naming

- Accept `&str`, `&[T]`, or another borrowed view when the operation only needs access to that view.
  Preserve stronger types such as `&[T; N]` when their bounds are part of the API. Owned inputs are
  appropriate when storing, transferring, or consuming ownership, including reuse of their storage.
- Return a borrow when exposing an existing view with a suitable lifetime. Return an owned value
  when independence is required. Do not force callers into shared ownership merely to avoid a copy.
- Use `as_*` for cheap view-like conversions, `to_*` for conversions that commonly borrow their
  source and may do work, and `into_*` for consuming conversions. These names communicate a
  contract, not an exact complexity guarantee; follow established standard-library conventions.
- Use `iter`, `iter_mut`, and `into_iter` consistently with their access or consumption semantics.
  Accessors normally use the field/concept name without `get_`; preserve conventional `get` names
  for lookup operations. Avoid renaming stable public APIs solely to match a preference.
- Implement `From` for appropriate infallible conversions and `TryFrom` for fallible ones. Do not
  hide failure behind a panic or a default to obtain an infallible signature. Keep range and packed
  representation reasoning in the [low-level reference](low-level-rust.md).

## Construct valid values and expose useful boundaries

- Establish invariants in constructors and preserve them through mutation. Fallible construction
  should return the established error type. Derive or implement `Default` only when it produces a
  meaningful valid value; do not expose fields that let safe callers bypass a required invariant.
- Consider enums for distinct alternatives and newtypes for values that are easy to confuse. Use
  them when they prevent realistic misuse or clarify the API, rather than wrapping every primitive.
  A builder is useful for genuinely complex configuration, not a prerequisite for every constructor.
- Prefer private or `pub(crate)` implementation details and deliberate public exports. Keep related
  data and operations together; extract shared helpers where their contract belongs.
- Keep the method surface small and idiomatic. Prefer an existing operation or a standard trait
  implementation over adding synonymous inherent methods or wrappers around the same behavior.
  A convenience method should simplify a demonstrated caller pattern, enforce an invariant, or
  express a distinct operation; a shorter call alone does not justify another public entry point.
  Do not add parallel constructors, accessors, or conversion methods for hypothetical future use.
- Add traits or generic parameters for an actual caller need, implementation variation, or useful
  static constraint. Prefer a concrete interface when abstraction adds no useful boundary. Choose
  static or dynamic dispatch from ownership and use cases; neither establishes a speed advantage
  without relevant evidence.
- Require each generic bound to serve the implementation or public contract. Avoid adding `Debug`,
  `Clone`, `Send`, `Sync`, or `'static` for convenience; retain bounds required for soundness.
- Derive traits when their semantics are valid. Check that equality, hashing, and ordering agree;
  derived ordering follows representation and may not match domain ordering. `Copy` is a value/API
  decision, not a universal byte-size rule. Use `#[must_use]` where silently ignoring a result is
  likely a mistake, following host policy rather than marking every function mechanically.

Before adopting a public change, inspect downstream callers, trait implementations, persistence,
and documented compatibility requirements. A more idiomatic signature can still be a breaking
change; keep that decision distinct from local formatting and lint cleanup.

## Hot-path cost contracts

When an API participates in a hot path, identify the costs that callers depend on:

- Separate construction, first use, steady-state operation, and reset. Allocation during setup
  may be appropriate even when repeated calls must reuse storage. Preserve the intended timing
  boundary; do not impose allocation-free behavior on every API.
- Establish input domains at boundaries using validation, constructors, types, or static bounds.
  Carry those guarantees into kernels where practical, while retaining checks required for
  soundness. Moving validation must preserve every safe caller's behavior and failure contract.
- Make scratch-buffer ownership, capacity limits, and full/overflow behavior explicit. Preserve
  deliberate reuse rather than hiding allocation or growth inside a convenience wrapper.
- Review copies in arguments, return values, closures, and temporary arrays. `Copy` permits copying;
  it does not establish a negligible cost. Preserve deliberate independent state snapshots, and
  inspect optimized code when a proposed rewrite depends on copies or allocations being eliminated.

## Official references

- [Rust API naming conventions](https://rust-lang.github.io/api-guidelines/naming.html): conversions, getters, and iterators.
- [API flexibility](https://rust-lang.github.io/api-guidelines/flexibility.html): borrowed inputs and encapsulation.
- [API type safety](https://rust-lang.github.io/api-guidelines/type-safety.html): enums, newtypes, and static distinctions.
- [`From`](https://doc.rust-lang.org/std/convert/trait.From.html) and [`TryFrom`](https://doc.rust-lang.org/std/convert/trait.TryFrom.html): conversion contracts.
- [`Eq`](https://doc.rust-lang.org/std/cmp/trait.Eq.html), [`Hash`](https://doc.rust-lang.org/std/hash/trait.Hash.html), and [`Ord`](https://doc.rust-lang.org/std/cmp/trait.Ord.html): consistency requirements for value traits.
