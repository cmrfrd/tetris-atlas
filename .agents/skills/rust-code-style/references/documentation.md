# Documentation and doctests

Use this reference for public API docs, examples, or rustdoc failures. Read the actual behavior,
callers, and host documentation policy before describing a contract.

## Describe the caller's contract

Start with what the item does and why a caller would use it. Include units, ordering, bounds,
ownership, side effects, and return meaning when they are not obvious. Explain mechanisms only
when they help a caller use the API or understand a required invariant.

Use sections when they add relevant information:

- **`# Errors`:** conditions producing recoverable errors and useful distinctions between them.
- **`# Panics`:** documented panic conditions, including required bounds, where callers need them.
- **`# Safety`:** preconditions that callers of an unsafe API must uphold. Safe wrappers establish
  their own unsafe-operation preconditions; they must not silently delegate those obligations.
- **`# Examples`:** representative use, including a boundary or error case when it clarifies the API.

Use intra-doc links to related items instead of repeating their definitions. Keep local comments
for non-obvious reasons, workarounds, or invariants; follow host policy for inline safety comments.
Keep sections only when they add contract information. A `# Returns` paragraph that repeats the
opening sentence, or a comment that narrates an assignment, adds maintenance without explanation.
Prefer a concise description; retain non-obvious bounds, failure conditions, ownership, and reasons.
Avoid boilerplate `expect` or lint-exception messages: identify the actual failed operation or
established invariant. Do not add empty sections or enable workspace lints solely to fit a template.

## Choose what an example verifies

| Fence | Use when | What it checks |
|---|---|---|
| `rust` or an untagged fence | A deterministic example can run in the test environment | Compilation and execution; assertions verify results |
| `no_run` | Execution needs external services, files, or side effects inappropriate for the suite | Compilation only |
| `compile_fail` | Rejection is the documented API property | Compilation must fail; ensure the cause is the intended restriction |
| `text`, `sh`, or another actual language | A diagram, command, or non-Rust illustration | Not compiled as a Rust doctest |
| `ignore` | The example genuinely cannot be checked in supported doctest environments | Skipped; record why and what remains unverified |

Include imports and setup, hiding incidental Rust boilerplate with rustdoc's `# ` lines when
helpful. Keep meaningful assertions visible. Hidden lines still compile and run. `no_run` is not
a fix for compilation errors, and `compile_fail` must not pass merely because imports are missing.

## Repair and verify

Reproduce with the host's relevant package/feature doctest command and declared toolchain. Inspect
the extracted example's imports, crate path, types, feature gates, and edition. Nightly-only APIs
may require example-crate feature attributes; the library's own attributes are not automatically
its examples' attributes. Use explicit supported example setup or the host's deliberate
`doc(test(attr(...)))` configuration rather than disabling the test.

For a claimed rejection, also compile a nearby valid case and check the negative diagnostic so
an unrelated error cannot masquerade as verification. Re-run affected doctests after repairs and
build relevant docs to check links under the host's configured rustdoc lint policy. Ordinary
tests, doctests, and rendered-doc builds provide different evidence; report which actually ran.

## Official references

- [Rust API documentation guidance](https://rust-lang.github.io/api-guidelines/documentation.html): useful examples and error/panic/safety contracts.
- [Rustdoc documentation tests](https://doc.rust-lang.org/rustdoc/write-documentation/documentation-tests.html): hidden setup and example attributes.
- [Intra-doc links](https://doc.rust-lang.org/rustdoc/write-documentation/linking-to-items-by-name.html): resolving item links.
- [Rustdoc lint policy](https://doc.rust-lang.org/rustdoc/lints.html): broken links and other documentation diagnostics.
