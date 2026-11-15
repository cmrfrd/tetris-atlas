# Proof obligations

Read the section relevant to the claim. Obtain actual domain definitions, source locations, and
accepted verification methods from the host project's AGENTS.md and current implementation.

## Statement sanity

Check the actual statement against the intended claim, including implicit parameters, definitions,
notation, and instance-dependent operations. Look for contradictory assumptions, empty domains,
missing initial cases, and conclusions already assumed by a hypothesis. A vacuously true theorem
may be valid while leaving the intended claim unresolved. When the claim concerns a concrete
system, establish that its intended inputs or initial states satisfy the stated assumptions.
Do not require every abstract conditional theorem to supply an inhabited instance; justify its
applicability when using it for the concrete result.

## Transition systems and online decisions

For a candidate invariant set `W` and policy, establish:

1. **State meaning.** Specify the complete state required to determine permitted choices, legal
   actions, and successors. Validate representations and references. Approximate membership or
   component-wise matches do not establish exact state identity.
2. **Choice order.** Write the quantifiers explicitly. In an online adversarial model, every
   permitted environment choice must have a valid response after that choice is observed, without
   knowledge of later choices. One favorable sequence or a response chosen with future information
   proves a different claim. Winning and losing claims need their respective quantifier order.
3. **Faithful transitions.** Recompute selected actions under the authoritative transition rules,
   including auxiliary state updates, exceptional cases, and normalization. Validate the complete
   successor, rather than a convenient projection or producer-supplied edge alone.
4. **Inductive closure.** Every required successor remains in `W` and has its own complete
   obligations. Unknown, skipped, unexpanded, or resource-limited cases remain unresolved. A cycle,
   strongly connected component, empty queue, progress ratio, or finite successful run does not
   establish universal closure.
5. **Initial conditions.** Establish the property for every initial state covered by the claim.
   Membership in the certified invariant set suffices. If a separate entry policy is used, prove
   guaranteed finite entry and safety for every permitted intervening choice; a single successful
   path is insufficient. Cover both the entry policy and the invariant continuation.

These obligations support an induction over transitions. A closed invariant within a restricted
carrier may establish the desired safety strategy without covering all reachable states. Failure
within that carrier alone does not establish failure in the unrestricted system. Separately justify
reachability or global-coverage claims, and report their actual coverage denominator.

Useful negative controls include a missing choice, an illegal action, an incorrect auxiliary-state
update, and a successor outside `W`. Select controls relevant to the checker. Finite replay can
expose a counterexample but cannot replace a universal closure argument.

## Implementation invariants

- Distinguish a property of an abstract specification from evidence that the implementation
  realizes it. Map definitions and modeled steps to current code, including the granularity of
  operations assumed atomic.
- For transition invariants, establish the initial case and preservation under every permitted
  action. A deterministic fixture or sampled input list does not cover an unrestricted domain.
- For bounded arithmetic, packed data, or specialized kernels, state representation orientation,
  integer widths, shift/range limits, initialization and index bounds. Check boundaries and rejected
  configurations. Generalizing from one size or type requires an argument for the other cases.
- Match numeric models explicitly: Lean's `Nat` subtraction truncates at zero, `Int` subtraction
  does not, and fixed-width operations may wrap. Check casts, division by zero, shifts, and the
  implementation's overflow or failure behavior. Using unbounded arithmetic for machine values
  requires bounds or an appropriate correspondence theorem; matching type widths alone is
  insufficient. A theorem about ideal arithmetic does not establish the machine-level claim.
- A reused helper may correlate errors between implementation and oracle. Derive independent
  expectations for the property being checked. Test scaffolding and counterexample search are
  evidence with stated limits, even when they are valuable components of a proof effort.

## Reversible encodings and identifiers

- Fix the admitted value domain, representation constraints, and identifier interval. Admissibility,
  reachability, and satisfaction of a behavioral property are separate claims.
- Establish `decode(encode(value)) == value` for every admitted value and
  `encode(decode(id)) == id` for every valid identifier. Justify exact counts, uniqueness,
  completeness, and rejection outside those domains. Sampled round trips are empirical evidence;
  exhaustive enumeration establishes only the finite configuration actually covered.
- Show that a specialized path preserves the specification's domain and mapping, or document an
  intentional change. Test just inside and outside its guard. If construction is evaluated before
  the guarded call, place and verify the guard at that construction boundary too.
- A new bijection can reorder all existing identifiers while still passing new-code round trips.
  Treat persisted identifiers as a compatibility contract: preserve their meaning or specify the
  required decoder, migration, reindexing, or fresh dataset within the authorized task. Recheck
  dependent certificates or artifacts after an encoding change.

## Computational certificates

Separate three obligations:

1. **Acceptance.** The identified checker accepted the identified artifact under the recorded
   configuration. Cover parsing and decoding, not just an already decoded ideal witness.
2. **Soundness.** Acceptance implies the stated property under explicit assumptions. For a formal
   checker, connect its executable Boolean result to a theorem shaped like
   `check certificate = true → claimed_property certificate`. If soundness has only been reviewed
   or tested, report that evidence class rather than claiming a machine-checked implication.
3. **Correspondence.** The checked property and modeled operations describe the intended system.
   A theorem about an abstract checker does not automatically verify a separate implementation,
   its parser, its arithmetic, or its serialized inputs. Identify any remaining trusted bridge.

Where practical, keep expensive witness discovery separate from a small verifier whose soundness
can be justified once and reused. The producer may be heuristic; verification must cover every
obligation needed for the claim. A sound but incomplete checker may reject a valid witness;
inferring invalidity from rejection also requires completeness. Ruling out all solutions requires
a complete argument over the search domain. A rejection, timeout, or exhausted search therefore
does not by itself prove that no witness exists.
