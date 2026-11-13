# Semantic rewrite checks

Use this reference before replacing explicit control flow with shorter syntax. Compare valid
outputs, errors/panics, side effects, and relevant resource costs. A successful lint check alone
does not establish equivalence.

## Eager and lazy work

`option.unwrap_or(build_default())` evaluates `build_default()` even when the option is `Some`.
`option.unwrap_or_else(build_default)` calls it only for `None`. Similarly, compare `ok_or` with
`ok_or_else`, `map_or` with `map_or_else`, and `bool::then_some` with `bool::then`.

Choose from the intended evaluation contract. A lazy version can avoid unused allocation, but
also changes when logging, counters, mutation, panics, or ownership moves occur. Do not introduce
eager work merely because it shortens a branch, or remove an intentional side effect as cleanup.

## Loops, iterators, and errors

Before rewriting a loop, identify its traversal order, early-exit condition, accumulator/overflow
behavior, and which elements it must visit. For example, `items.iter().all(check)` stops on the
first false result; it does not replace a loop that must call `check` on every item for diagnostics.
Likewise, collecting an iterator of `Result` values into a `Result<Vec<_>, _>` stops at an error;
discarding errors with `filter_map(Result::ok)` changes the failure contract.

Iterator adapters are generally lazy until consumed. Moving work into an unused adapter can
remove it entirely; adding `collect` can allocate or move effects earlier. Check whether `.iter()`,
`.copied()`, `.cloned()`, or `.into_iter()` preserves the required ownership and value semantics.
Keep an explicit loop when its branching or effects are clearer. Neither style guarantees better
generated code.

## Guards, temporaries, and destruction

An extracted variable, a combined expression, or a rewritten `match`/`if let` can change a
temporary's lifetime. For lock guards, borrows, file handles, and cleanup objects, identify the
intended release point before editing. A local named `_guard` still owns its value; changing
`let _ = mutex.lock()` into `let _guard = mutex.lock()` can keep a lock held for the enclosing
scope. Use an explicit block or `drop(guard)` when an exact release point matters.

Recheck destructor order and panic/early-return paths. For async code, keep blocking lock guards
out of suspension points unless the design explicitly supports and justifies that lifetime.
Consult the host edition and toolchain: temporary scope rules can differ across editions.

## Verify the distinction that could change

When needed, test both fallback branches, first/middle/last failure, visit order/count, or guard
release before the next operation. Select tests for observable behavior, not the spelling of the
rewrite. For a hot path with uncertain cost, use a controlled performance comparison; this
reference does not require a benchmark for every equivalent formatting change.

## Official references

- [`Option`](https://doc.rust-lang.org/std/option/enum.Option.html): eager/lazy fallbacks and combinators.
- [`bool::then`](https://doc.rust-lang.org/std/primitive.bool.html#method.then): conditional lazy evaluation.
- [`Iterator::all`](https://doc.rust-lang.org/std/iter/trait.Iterator.html#method.all): short-circuiting behavior.
- [Destructor and temporary scopes](https://doc.rust-lang.org/reference/destructors.html): destruction timing.
- [Edition 2024 temporary-scope changes](https://doc.rust-lang.org/edition-guide/rust-2024/temporary-if-let-scope.html): `if let` lifetime changes.
