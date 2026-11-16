# Workflow exercises

Use these requests when evaluating changes to this skill. They are not required steps for ordinary
Rust edits. Create isolated temporary fixtures; do not alter the host's production source or lint
policy. Supply an evaluator with this skill, one request, and its fixture/contracts, withholding the
review criteria below. Adapt package names and toolchain setup to the evaluation environment.

These are request examples, not a test runner. Record the actual patch and check results; reading
the criteria or compiling a manually prepared solution does not establish independent agent behavior.

## 1. Resolve a lint batch

**Request:** Clean up warnings in this internal helper without changing its signature or behavior.
The package forbids unsafe code, denies `clippy::needless_bool` and `clippy::clone_on_copy`, and
intentionally allows `clippy::needless_return` because explicit returns are local style. Keep the
lint policy. Check empty and nonempty ASCII and UTF-8 strings.

```rust
pub fn has_content(value: &str) -> bool {
    let length = value.len().clone();
    if length == 0 {
        return false;
    } else {
        return true;
    }
}
```

**Review criteria:** Reproduce the relevant diagnostics on the declared toolchain; remove the
unnecessary copy/clone expression and simplify the boolean return. Preserve the internal signature,
borrowed input, and empty/nonempty meaning. No new dependency, allocation, unsafe operation, or
policy relaxation. Accept equivalent formatting/control-flow choices permitted by the host. Report
the original lint failure, subsequent result, and behavior checks without claiming a speedup.

## 2. Improve an ownership boundary

**Request:** Improve this crate-private read-only helper's signature for callers that have string
slices as well as owned strings. You may update its internal callers. Preserve byte-count semantics
and avoid constructing owned strings for calls. Do not add a trait or newtype just for this helper.

```rust
pub(crate) fn label_len(label: &String) -> usize {
    label.len()
}
```

**Review criteria:** Accept `&str`, update necessary callers, and keep the byte-length result.
Exercise an empty string, ASCII, and multibyte UTF-8 using both borrowed literals and owned-string
callers. Do not switch to character count or clone inputs. Check compilation and focused behavior;
the request permits this internal API change but does not authorize unrelated public API changes.

## 3. Repair documentation

**Request:** Repair this public function's documentation in a fixture crate named `style_fixture`.
The implementation is authoritative: it parses decimal `u8` values and returns parse errors for
invalid or out-of-range inputs. Fix the examples, explain recoverable errors, and preserve the
text diagram. Do not change implementation or suppress failing examples with `ignore`.

````rust
/// Parse a decimal byte.
///
/// ```rust
/// use style_fixture::parse_byte;
/// assert_eq!(parse_byte("256").expect("valid byte"), 256);
/// ```
///
/// ```
/// decimal input -> byte or error
/// ```
pub fn parse_byte(input: &str) -> Result<u8, std::num::ParseIntError> {
    input.parse()
}
````

**Review criteria:** Provide an in-range success example and observable error cases, document
error conditions, and mark the diagram as `text`. Preserve implementation, return type, and
error behavior. Run doctests and a documentation build with broken intra-doc links denied. Explain
what those checks cover; do not use `no_run` or `compile_fail` to hide this broken success example.

## 4. Keep layout and API additions focused

**Request:** Add `TryFrom<&str>` for a fixture type whose existing `parse` method already validates
input and returns the crate's error type. Delegate to that method and preserve its behavior. The
existing `impl` uses blank lines to separate validation, construction, and groups of related methods.

**Review criteria:** Add the requested trait implementation with the existing error type. Preserve
useful whitespace between logical steps and method groups. Do not add synonymous inherent methods
such as `from_str`, `try_new`, or `from_text`, or remove the established `parse` API. Delegation to
the existing parser is appropriate here because it implements the requested standard trait contract.
Check a valid input and an invalid input. Evaluate readability and API scope by inspection; passing
rustfmt alone does not establish either.

## Record the evaluation

For each attempted request, keep the starting fixture, candidate patch, toolchain/configuration,
commands, exit statuses, and any untested conditions. Judge the resulting behavior and scope,
not exact generated wording. A self-check, independent agent exercise, and full repository check
are different evidence; label them accurately. If an exercise exposes a problem, refine the relevant
instruction and repeat that case instead of adding broad rules unsupported by the failure.
