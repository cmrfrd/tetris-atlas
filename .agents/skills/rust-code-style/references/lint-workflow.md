# Lint-fix workflow

Use this procedure for warning batches or lint-policy work. Obtain package names, required checks,
and legal feature combinations from the host guide and manifests.

## Locate the effective policy

| Source | What to inspect |
|---|---|
| Workspace and package `Cargo.toml` | Lint levels, group priorities, and whether members opt into workspace lint inheritance |
| Source attributes | Local exceptions, reasons, conditional attributes, and expected diagnostics |
| `clippy.toml` or `.clippy.toml` | Options such as thresholds and test exceptions; these files do not set lint levels |
| Toolchain, Cargo configuration, CI, and invocation | Available lints/APIs, target/features, command-line flags, and environment overrides |

Workspace lint tables do not apply to members automatically: check `[lints] workspace = true` in
each affected member. In Cargo lint tables, broad groups can have lower priority than individual
rules. Do not copy Cargo's `priority` syntax into Rust lint attributes. Check formatter settings
separately; formatting success says nothing about lint or behavioral correctness.

## Reproduce, classify, and resolve

1. **Reproduce the diagnostic.** Run the host's lint command for the affected scope. Record its
   toolchain, package/target/features, lint name, location, and exit status. Preserve existing
   failures separately. For a large batch, group related causes rather than changing every warning
   at once; a shared helper or macro may explain many diagnostics.
2. **Read the suggested change in context.** Inspect callers, generated or conditional code, and
   the rule's documentation. Decide whether it identifies a bug, a clear simplification, or an
   intentional pattern. For const or macro expansion, examine the instantiated bounds and guards
   rather than assuming that an apparently unreachable index is safe.
3. **Choose the smallest justified resolution.** Fix bugs and clear simplifications. If a rewrite
   changes ownership, failure semantics, resource lifetimes, or required cost characteristics,
   evaluate those changes explicitly. Use a narrowly scoped exception when the pattern is
   intentional and host policy permits it. Change shared lint policy only when that is the task
   and the rationale applies across its scope.
4. **Inspect the patch.** Automated suggestions are candidates, not proof. Use `cargo clippy --fix`
   only within the authorized edit scope and when the checkout permits safe use; do not bypass
   dirty-worktree protections just to apply suggestions. Check for API changes, eager work,
   hidden copies/allocations, and unrelated formatting churn.
5. **Recheck and close.** Format affected code, rerun the diagnostic with the original relevant
   configuration, and select behavior/doctest/feature checks for the changed contract. Complete
   the host's broader gates when required. Report fixed, deliberately allowed, and unresolved
   diagnostics with their scope; a smaller successful command does not supersede a larger failure.

## Exceptions and warning-free claims

Use `#[expect(..., reason = "...")]` when a particular diagnostic is expected to occur reliably;
it can expose an obsolete suppression through `unfulfilled_lint_expectations`. Whether that
warning fails a check depends on the effective lint policy. Use a scoped `allow` when intentionally
permitting a pattern without requiring a diagnostic in every supported configuration. Follow host
policy for reasons, and explain the actual invariant or tradeoff rather than merely naming the lint.

`-D warnings` does not enable every Clippy lint or reactivate explicitly allowed rules. Default
target selection may also omit optional code. Describe a pass as clean under the tested policy
and configuration, and disclose skipped or incompatible feature/target combinations.

## Official references

- [Cargo workspace lints](https://doc.rust-lang.org/cargo/reference/workspaces.html#the-lints-table): inheritance and member opt-in.
- [Cargo lint settings](https://doc.rust-lang.org/cargo/reference/manifest.html#the-lints-section): levels and priorities.
- [Clippy configuration](https://doc.rust-lang.org/clippy/configuration.html): configuration lookup, options, and lint levels.
- [Clippy lint documentation](https://rust-lang.github.io/rust-clippy/master/index.html): rule intent and applicability; check against the pinned toolchain.
- [Rust diagnostic attributes](https://doc.rust-lang.org/reference/attributes/diagnostics.html#lint-check-attributes): `allow`, `expect`, and unfulfilled expectations.
