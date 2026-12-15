---
name: rust-code-style
description: Write, review, and refactor Rust using the host repository's conventions, ownership and error contracts, lint policy, and supported toolchain. Use for Rust APIs, modules, formatting, lint fixes, and low-level representation decisions; optimization experiments and requested proof or certificate work use their corresponding workflows.
---

# Rust code style

Produce a focused, readable change with explicit behavior and validation. Start with the host
[AGENTS.md](../../../AGENTS.md) for shared policy and required checks; follow applicable crate-level
or local guidance for the affected code.

## 1. Establish the contract

- Read the affected implementation, callers, owning crate manifest, and relevant documentation.
  Establish the behavior, public API, encoding, and cost contracts the change must preserve.
- Inspect the applicable toolchain, Cargo, rustfmt, and Clippy configuration when policy is unclear.
  Use the declared toolchain and supported features; do not import settings or newer APIs from an
  example without checking them. Confirm how shared policy reaches each affected crate.
- Select the affected packages, targets, features, and meaningful checks before editing. A review
  without edits may remain read-only; distinguish conclusions from inspection and execution.

## 2. Make the change

### Ownership, APIs, and organization

- Use blank lines to separate logical steps within functions and groups of related items in an
  `impl` or module. Preserve useful existing separation when editing; keep closely related
  statements together rather than inserting a blank line after every statement.
- Keep modules, visibility, and responsibilities aligned with the host architecture. Put a shared
  primitive where its invariant belongs; avoid indirection solely to share a small amount of syntax.
- Group named constants for limits, sizes, thresholds, and tuning near the top of the file that owns
  them. Use that definition across callers and derive related values from it. Keep obvious literals,
  narrowly scoped constants, and fixture data close to their use when that improves readability.
- Make ownership clear in signatures. Borrow for access, move when ownership is transferred, and
  copy or clone deliberately when an independent value is needed. Decide from actual use and
  representation rather than an arbitrary byte-size cutoff.
- Choose matching, loops, iterators, and early returns for clear control flow. Preserve relevant
  allocation, copying, evaluation-order, and cost contracts. Shorter syntax does not establish
  equivalent generated code or justify changing an established hot path.
- Add abstractions when they express a real boundary or remove meaningful duplication. Preserve
  established API/error types unless the task calls for changing them. Style cleanup alone does
  not justify dependencies or a toolchain upgrade.
- Favor a small, idiomatic API with one clear way to perform each operation. Add wrapper or
  convenience methods only for a concrete caller need or meaningful contract; avoid redundant
  aliases, forwarding layers, and speculative methods that enlarge an `impl` without useful behavior.

For API and cost-contract changes, read [API design decisions](references/api-design.md).
For control-flow cleanup, use [Semantic rewrite checks](references/semantic-rewrites.md).

### Failure behavior and lint decisions

- Propagate recoverable failures in the established Result/error types with useful context. Validate
  external values before relying on internal invariants; follow the host's error-handling policy.
- Use assertions or contextual `expect` only where the policy permits them and the invariant or
  failure contract justifies them. When replacing an `unwrap`, decide whether failure should
  propagate or represents an established invariant; changing its spelling does not decide that.
- Preserve deliberate failure and overflow semantics. Do not mask errors with defaults or change
  arithmetic behavior merely to satisfy a lint.
- Fix diagnostics while preserving the contract. Keep justified exceptions scoped and follow host
  policy for reasons. Do not weaken shared policy to hide a local failure.

For lint fixes, exceptions, or configuration changes, follow the
[Lint-fix workflow](references/lint-workflow.md).

### Documentation and low-level changes

- Document observable behavior, important invariants, bounds, and caller obligations. Explain
  non-obvious reasons in comments rather than narrating the code. Isolate test-only helpers from
  production builds and language-tag non-Rust examples so rustdoc does not compile them as Rust.
- Document unsafe API preconditions and establish them at safe abstraction boundaries. Follow the
  host's convention for inline annotations; comment presence alone does not establish soundness.
- For representation, unsafe code, code generation, or concurrency changes, read
  [Low-level Rust decisions](references/low-level-rust.md).

For documentation or example repairs, read [Documentation and doctests](references/documentation.md).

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

Use the performance workflow for optimization experiments, material or uncertain hot-path cost
changes, and performance claims. Routine cleanup does not require a full optimization experiment.
Establish ordinary safety and semantic invariants here; use the proof workflow for requested proofs
or certificate work. Lint success alone does not establish those invariants.

## 4. Close with evidence

Review the diff for unrelated edits, changed failure behavior, hidden costs, conditional code, and
stale documentation. Report the change and its contract, commands/configurations and outcomes,
skipped checks, and existing failures separately from regressions. Keep conclusions within the
scope actually checked.

When editing this skill, use the [workflow exercises](examples/workflow-exercises.md) to evaluate
the instructions; they are not additional gates for ordinary Rust changes.
