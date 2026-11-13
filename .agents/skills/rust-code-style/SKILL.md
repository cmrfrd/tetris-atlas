---
name: rust-code-style
description: Write, review, and refactor Rust using the host repository's conventions, ownership and error contracts, lint policy, and supported toolchain. Use for Rust APIs, modules, formatting, lint fixes, and low-level representation decisions; measured optimization and correctness arguments need their corresponding workflows.
---

# Rust code style

Produce a small, readable change whose behavior and validation are explicit. Read the host
repository's [AGENTS.md](../../../AGENTS.md) for project architecture, semantic contracts,
conventions, and required checks. Resolve commands and repository paths from that guide.

## 1. Establish the contract

- Read the affected implementation, callers, and owning crate manifest. Identify the behavior,
  public API, encoding, and performance characteristics that the requested change must preserve.
- Inspect the applicable toolchain, Cargo, rustfmt, and Clippy configuration when policy is unclear.
  Use the declared toolchain and supported features; do not import settings or newer APIs from an
  example without checking them. Confirm how shared policy reaches each affected crate.
- Select the affected packages, targets, features, and meaningful checks before editing. A review
  without edits may remain read-only; distinguish conclusions from inspection and execution.

## 2. Make the change

### Ownership, APIs, and organization

- Keep modules, visibility, and responsibilities aligned with the host architecture. Put a shared
  primitive where its invariant belongs; avoid indirection solely to share a small amount of syntax.
- Make ownership clear in signatures. Borrow for access, move when ownership is transferred, and
  copy or clone deliberately when an independent value is needed. Decide from actual use and
  representation rather than an arbitrary byte-size cutoff.
- Choose matching, loops, iterators, and early returns for clear control flow. Preserve relevant
  allocation, copying, evaluation-order, and cost contracts. Shorter syntax does not establish
  equivalent generated code or justify changing an established hot path.
- Add abstractions when they express a real boundary or remove meaningful duplication. Preserve
  established API/error types unless the task calls for changing them. Style cleanup alone does
  not justify dependencies or a toolchain upgrade.

For signatures, naming, constructors, visibility, trait boundaries, or hot-path cost contracts, read
[API design decisions](references/api-design.md). For control-flow or combinator cleanup, use
[Semantic rewrite checks](references/semantic-rewrites.md) to check evaluation and resource lifetime.

### Failure behavior and lint decisions

- Propagate recoverable failures in the established Result/error types with useful context. Validate
  external values before relying on internal invariants; follow the host's error-handling policy.
- Use assertions or contextual `expect` only where the policy permits them and the invariant or
  failure contract justifies them. When replacing an `unwrap`, decide whether failure should
  propagate or represents an established invariant; changing its spelling does not decide that.
- Preserve deliberate failure and overflow semantics. Do not mask errors with defaults or change
  arithmetic behavior merely to satisfy a lint.
- Fix a lint when the rewrite is clear and preserves the contract. Scope justified exceptions
  narrowly and explain them as required by host policy. Choose `allow` or `expect` according to
  intent and toolchain support; an expectation is useful only if its diagnostic reliably fires in
  the intended configurations. Do not weaken shared policy to hide a local failure.

For warning batches or lint configuration changes, follow the
[Lint-fix workflow](references/lint-workflow.md): reproduce, classify, fix or justify, inspect, and
recheck. Keep lint levels separate from configurable lint behavior.

### Documentation and low-level changes

- Document observable behavior, important invariants, bounds, and caller obligations. Explain
  non-obvious reasons in comments rather than narrating the code. Isolate test-only helpers from
  production builds and language-tag non-Rust examples so rustdoc does not compile them as Rust.
- Document unsafe API preconditions and establish them at safe abstraction boundaries. Follow the
  host's convention for inline annotations; comment presence alone does not establish soundness.
- For casts, packed data, generic bounds, unsafe storage, code-generation changes, or concurrency,
  read [Low-level Rust decisions](references/low-level-rust.md) before changing those operations.

For API documentation or example repairs, read
[Documentation and doctests](references/documentation.md), including how to select executable,
compile-only, rejection, and non-Rust examples.

## 3. Verify the result

Run focused checks while iterating, then satisfy the host's required completion or merge gates.
Derive exact commands and legal feature combinations from the repository rather than a generic
all-features command. Use locked dependency resolution when required by the host policy.

| Concern | Choose verification for |
|---|---|
| Formatting and lint fixes | Configured formatting; strict lint checks for affected targets and features |
| Behavior or error paths | Focused regression/boundary tests in the crate owning the contract |
| Public examples or static API bounds | Relevant doctests, positive use cases, and compile-fail cases |
| Conditional implementation | Supported target/feature branches and explicit disclosure of unavailable targets |
| Representation or unsafe storage | Independent equivalence checks and the relevant initialization/lifetime invariants |

Default builds may omit conditional code. Keep behavioral tests focused and reproducible; use
fixed seeds where randomness is useful. A reversible wording or formatting edit does not need a
new test that merely repeats its implementation.

If a rewrite may affect a hot path, preserve the original until the performance workflow
establishes the tradeoff. Inspection alone supports no speed claim. Changed semantic invariants
need their corresponding checks or argument beyond lint success.

## 4. Close with evidence

Review the diff for unrelated edits, changed failure behavior, hidden allocation/copying,
conditional code, and stale documentation. Report the change, preserved or intentionally changed
contract, exact checks/configurations run, failures, and checks not run. Separate existing failures
from regressions. A failed or unavailable check remains a reported limitation; a scoped pass is
not evidence that the whole workspace is clean.

## Evaluating this skill

When changing these instructions, use the [workflow exercises](examples/workflow-exercises.md) to
check that they lead to useful edits as well as appropriate restraint. These are skill-maintenance
exercises, not extra gates for every Rust change. Supporting references link to official Rust
documentation; check the host toolchain before adopting APIs or settings from current online docs.
