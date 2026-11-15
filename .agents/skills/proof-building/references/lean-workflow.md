# Lean proof workflow

Use this reference for Lean 4 formalization, proof repair, and review. Obtain project paths,
accepted trust assumptions, and required targets from the host guide and current Lake project.
Use the existing tools; this procedure requires no particular editor, plugin, or external service.

## Orient and confirm the statement

- Inspect `lean-toolchain`, the Lake configuration, dependency revisions, target imports, and
  nearby declarations. Keep the pinned versions. Identify which targets actually include the
  affected files; a successful default build may omit experimental or unimported modules.
- Establish the current diagnostics before editing. Distinguish environment or dependency failures
  from elaboration errors, open goals, and counterexamples. A failed proof attempt does not show
  that the proposition is false.
- Inspect the target's elaborated type, including implicit arguments and hypotheses. Useful
  commands include `#check @Namespace.target` and `#print Namespace.target`. Read the definitions
  and instances that determine its meaning. Apply the
  [statement sanity checks](proof-obligations.md#statement-sanity) before investing in a proof.
- For a nontrivial result, outline its mathematical argument and necessary intermediate statements.
  Work backward from the target to obligations, then prove them from available facts. Preserve
  the requested statement; surface a missing assumption or necessary correction explicitly.

## Search before adding lemmas

Search nearby project APIs and the pinned Mathlib source, when present. Try names, namespaces,
operators, and the shape of the desired statement. Read surrounding source to find the relevant
imports and common proof patterns. Check candidate declarations in the actual project context;
online documentation may describe a different revision.

When available, `exact?` and `apply?` can suggest existing results for the current goal; type-pattern
search is another useful route. Retain an explicit suggested application when it improves clarity.
Distinguish an exact match, a result needing adaptation, and a genuinely missing lemma. Do not infer
an API gap from one failed name search or require exhaustive searching before a small local proof.

## Iterate from actual goals

For an inductive argument, identify the induction object, invariant or motive, base cases, and
step obligations first. Keep changing parameters general enough for the recursive step; use
`induction ... generalizing ...` or revert relevant parameters when appropriate. If the induction
hypothesis cannot handle the next state or accumulator, reconsider the statement before adding
tactics. Prove a stronger helper when needed, then derive the original claim as a corollary.

Repeat for one focused obligation:

1. Inspect Lean's current goal and local hypotheses using available goal-state tools, or a
   temporary `trace_state` at the relevant tactic position. Do not invent intermediate states.
2. Choose a mathematical step supported by that context. Use typed `have`, `suffices`, or `calc`
   steps where they expose the argument, and focused `·` or `case` blocks for separate goals.
3. Make a small edit or speculative probe, then inspect the resulting goals and diagnostics.
   Check both whether a tool ran successfully and whether Lean accepted the candidate.
4. Apply successful probes to the real source and recheck it. A probe's success does not mean the
   file was edited. Remove routine diagnostic commands and temporary goal-state comments.

Temporary `sorry` or `admit` scaffolding, where permitted by the project, represents open work.
Never mark a dependent result complete until its required obligations are discharged. Extract a
helper when it has a useful independent statement, removes unnecessary assumptions, or makes a
proof easier to maintain; avoid arbitrary proof-length thresholds and compulsory extraction.

Choose automation for the goal's fragment: for example, `omega` for supported arithmetic goals,
`ring` for polynomial identities, or `simp` with relevant rewrite facts. Availability depends on
imports and version. Do not run a fixed tactic cascade regardless of the goal. Bound expensive
search and use the reported goals to guide the next attempt. When attempts repeat without new
information, reconsider the argument or isolate a smaller failure rather than cycling tactics.

Keep a short record of useful failed routes in the existing task notes. If blocked, preserve the
smallest useful failing fragment, exact goal and context, relevant imports, and the next unresolved
mathematical decision. Do not weaken the theorem or increase global limits to conceal the blocker.

## Keep proof structure and cost manageable

Prefer maintained API lemmas to repeatedly unfolding large implementation definitions. Unfold
when the definition's content is the subject of the proof or no useful abstraction exists.
Follow local style for naming, simplification, and instances; keep experimental changes local
instead of extending global simp sets or instances just to close one goal.

When later tactics depend on an intermediate simplified goal, consider `simp only [...]` to make
the chosen rewrites explicit. Use `simp?`, where available, to inspect a suggestion at that exact
site; do not copy lemma lists between similar-looking goals without checking them. Keep ordinary
closing `simp` calls when clear. Orient new simplification lemmas toward a consistent normal form
and check for rewrite loops rather than registering both directions of an equivalence globally.

For a slow proof, isolate the expensive declaration and distinguish dependency builds, elaboration,
tactic search, and kernel reduction. Use available profiling or heartbeat measurements before
raising limits. Scope any justified override narrowly. If a faster definition is introduced, state
and prove its equivalence over the required domain, including failure and boundary cases; carry
that equivalence through affected results. Do not trade away semantics or trust policy for speed.

## Validate the saved result

- Check saved source in its Lake environment. For example, replace the illustrative module and
  target names below with those discovered in the project:

  ```sh
  lake env lean MyProject/Module.lean
  lake build MyProject
  ```

- A file check is a focused check. Build affected dependencies first when needed, and validate
  affected importers and required project targets before delivery. Follow the host's additional
  checks. Record existing failures and targets not checked.
- Interactive and speculative sessions may retain old imports or configuration. Refresh or
  restart the relevant session after changes to dependencies, toolchain, or build options, following
  the tool's documented lifecycle. Confirm final results against the current saved source;
  cached acceptance is not evidence for changed dependencies.
- Inspect the final statement and run `#print axioms Namespace.target` for the claimed result.
  Compare its transitive dependencies with the host's trust policy. `sorryAx` exposes an incomplete
  dependency even when the target's own proof has no placeholder. Standard logical axioms and
  additional assumptions must be distinguished; do not require an empty axiom list by default.
  Native evaluation and external computation require an explicit account of their trusted bridge.
  A successful build or a text search for placeholders alone is insufficient.
- For a computed certificate, discharge the separate
  [acceptance, soundness, and correspondence obligations](proof-obligations.md#computational-certificates).
  State whether correspondence to a separate software implementation is proved or remains assumed.

Update maintained proof notes with the exact declaration, checked revision and result, remaining
dependencies, and next useful obligation. Reuse the project's tracking format rather than creating
a parallel status document.

## Authoritative references

Consult relevant sections on demand, checking examples against the project's pinned version:

- [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/): propositions,
  tactics, induction, and axioms.
- [Mathematics in Lean](https://leanprover-community.github.io/mathematics_in_lean/): mathematical
  proof patterns and Mathlib use.
- [Validating a Lean proof](https://lean-lang.org/doc/reference/latest/ValidatingProofs/): statement
  meaning, transitive axioms, and stronger checking when the task calls for it.
- [Mathlib style guidelines](https://mathlib.org/contribute/style.html): library conventions to
  apply where consistent with the host project's requirements.
