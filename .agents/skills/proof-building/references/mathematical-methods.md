# Mathematical methods for stateful systems

Use the section relevant to the claim; these are proof strategies, not a required sequence.
Obtain the actual state, observation, action, and transition definitions from the host project.
Apply the [proof obligations](proof-obligations.md) when checking the resulting argument.

## Choose the invariant and proof principle

For safety, seek an invariant containing the initial states, implying the desired property, and
preserved by every required transition under the proposed policy. The desired property alone may
be too weak to be inductive. Add auxiliary facts that explain why preservation holds, and prove
those facts initially and at every step. Strengthening the invariant must not exclude the actual
initial states or silently restrict the claim.

For an environment-first, fully observed system with deterministic successors, define a set
transformer `F(X)` containing the safe states where every permitted environment choice has a legal
controller response whose successor lies in `X`. A candidate `W` with `W ⊆ F(W)` supplies the
one-step obligations for an invariant policy. Prove monotonicity before using fixed-point results.
The greatest fixed point characterizes the full winning region under these model assumptions;
a smaller certified invariant can suffice for the initial-state claim. On a finite state space,
descending iteration from all safe states can compute that region if each step is complete.
Do not label a restricted search result as the unrestricted greatest fixed point.

For infinite behavior, use induction to cover every finite prefix of a consistent execution,
or a suitable coinductive/greatest-fixed-point argument. Also establish that execution can
continue: closure with an empty set of enabled choices can be vacuous. State deadlock and terminal
semantics explicitly, including termination of internal work used to implement one modeled step.

## Separate safety from eventual progress

An invariant proves that something bad never happens; it need not prove that a target is ever
reached. For guaranteed finite entry, termination, or completion, seek a ranking function into a
well-founded order that strictly decreases on every relevant non-target step. Prove preservation
of the safe domain as well as decrease. Natural-number and lexicographic ranks are useful choices,
but the rank must reflect all permitted adversarial behavior, not just a favorable execution.

If some steps preserve the rank, supply a separate argument forcing a decrease eventually.
Do not assume fairness unless it belongs to the claim. A cycle of nondecreasing steps can defeat
an eventual-entry argument while preserving safety. Lack of a simple rank is an unresolved proof
route, not evidence that progress is impossible. State whether a bound is uniform over all
executions or merely guarantees that each individual execution finishes.

## Justify abstraction, symmetry, and decomposition

To reduce the state space, define a relation or abstraction map between concrete and reduced
states. State which implication is needed and prove it: an abstract proof is useful only if its
property transfers in the required direction. For controller synthesis, preserve the order of
environment choices and controller responses, and show how selected abstract actions become legal
concrete actions with related successors. Account for every concrete state represented by an
abstract state. Ordinary graph simulation alone may not preserve an adversarial winning strategy.

A symmetry reduction needs preservation of legal choices, observations, the objective, and
transitions. Retain enough information to translate actions back from the canonical representative.
A quotient must not merge information states in a way that grants hidden knowledge or forgets
necessary policy memory. Treat an abstraction counterexample as potentially spurious until it can
be realized concretely; refine the abstraction when its lost distinctions cause the failure.

For decomposition, write each component's assumptions and guarantees, then prove that the composed
system supplies those assumptions. Circular assumptions are not discharged by having components
refer to each other. Use a simultaneous invariant or an appropriate fixed-point argument when the
reasoning is mutually dependent.

## Distinguish strategy existence from construction

State what a policy observes and what memory it carries. If history affects legal choices or
future behavior, include sufficient memory in the modeled state or justify a memoryless reduction.
Selected responses must agree whenever the policy receives the same information and memory.

Keep quantifier changes explicit. A separate plan for every future input sequence may use future
information; it does not establish one online policy. Likewise, strategies for each finite horizon
need an additional consistency or compactness argument to yield a single infinite strategy.
Check that the required hypotheses, such as finite branching when invoking the relevant theorem,
hold instead of treating increasingly long runs as an infinite witness.

Distinguish universal guarantees from probabilistic ones. Almost-sure success permits exceptional
executions of probability zero; it does not prove success for every legal execution. Long expected
lifetimes and finite statistical confidence also do not establish an infinite pathwise guarantee.

A classical existence proof can establish the theorem without providing executable code. If the
task also needs an implementation, identify how witnesses are obtained: for example, finite
decidable enumeration or a certified lookup table. Prove that the implemented selection satisfies
the existence theorem's obligations. Report noncomputable choices and extraction gaps explicitly;
do not impose constructive extraction when the requested result is only mathematical existence.

## Use counterexamples to refine the argument

Use boundary cases and small finite instances to test a proposed lemma or invariant before
expensive formalization. On failure, distinguish an actual counterexample to the claim from a
state outside the invariant's intended reachable domain, a failed abstraction, or a weak induction
hypothesis. A counterexample to preservation may reveal a missing auxiliary invariant rather than
a false safety claim. Recheck the initial and preservation obligations after every refinement.

Keep necessary conditions, sufficient constructions, and equivalences distinct. Failure of one
sufficient strategy does not refute existence of another. A small instance can refute a universal
claim that includes it; successful small instances do not establish all sizes without a separate
generalization argument. Reuse validated counterexamples as regression cases where practical.

## Further reading

- [Sociable Interfaces](https://luca.dealfaro.com/papers/05/frocos05.pdf), safety-games section:
  controllable predecessors and greatest fixed points. Match its move conventions to the model
  before applying a result.
- [Total correctness lecture](https://www.cs.cmu.edu/~mfredrik/15414/lectures/15-termination.pdf):
  ranking functions and progress obligations beyond invariants.
- [Concrete Semantics](https://concrete-semantics.in.tum.de/), free full book: semantics,
  correctness, and abstract interpretation. Its proofs use Isabelle/HOL; use the mathematical
  methods without assuming its syntax or tools apply to a Lean project.
