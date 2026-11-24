# Test six additional phase-zero destinations

The [nine-board target](SYMMETRIC-CATALOG.md) has twelve exact
phase-two predecessors and cannot be forced at a positive bag
boundary from empty. Add three reflected pairs of phase-zero
boards that already have checked next-bag programs.

## Choose the additions from checked exits

Stream the 12,739-option catalog and restrict new phase-zero
starts to ten occupied cells. Among the 29 reflection pairs
with a recorded option on each side, rank their best options
by how many distinct destinations fall outside the earlier
18-board phase-eight slice. Choose the best three pairs,
with 291, 390 and 426 destinations outside that slice,
respectively. Each selected option has zero destinations
inside it. This selects relatively compact checked exits
while leaving their renewal obligations open.

An independent catalog pass reproduces the six keys and
option digests. The 15-board case adds those keys to the
unchanged nine-board seed.

## Check the all-order result at full capacity

Use budget 200 for phase-two starts. Two inverse implementations
agree on 95 exact masks. Three masks hit caps and 29 depend on
unresolved layers. Independently verified upper layers extend
coverage to 119 masks. The full-bag upper layer is byte-identical
to the earlier nine-target result. Fresh compiled Bend checking
and replay accept every one of the twelve policies for all 5,040
orders each. Removed-leaf and wrong-bag controls are rejected.

The 15-board target has exactly the same all-order predecessor
as the nine-board target. The previous two-bag phase-four
obstruction therefore also applies to the enlarged target.
Repeating the obstruction at each relevant phase-four boundary
excludes a guaranteed positive-time return into these 15 boards
from empty. A bag-closed family reachable from empty must have
a phase-zero board outside the expanded set.

## Check the stronger I-first branch

Both inverse implementations complete the six-piece mask after
I. It grows from 28 winning states to 30. The two added states
are reflections of each other. Each has a 63-row online policy
that reaches a single new ten-cell phase-zero board on all 720
remaining orders. Compiled Bend and separate Game replay accept
both policies and reject the removed-leaf and wrong-bag controls.

Invert the I move into the old and expanded suffix sets, checking
both with a second enumerator. Full-boundary starts with a
winning response to I grow from 2,358 to 2,632. All 274 additions
have 42 to 82 occupied cells and heights seven through eleven.
An exact join finds none among the 235,681 boards in the audited
[fourth-bag frontier](FIVE-PHASE-RETURN.md). These two suffix
policies improve coverage for I-first play on other boards.
Their ingress from empty and renewal remain open.

The exact and upper passes used four workers and took 141.2 and
58.7 seconds, with peak observed RSS of 210.4 and 190.3 MiB per
command. At revision `21fb4f87`, the checked artifacts under
`artifacts/compact-phase-zero-expansion/` have delivery SHA-256
`4118d5951744a82a1fe20be98027c579d581d11d3a3fabd8381b945cced7ba8f`.
Focused selection, inverse and replay checks passed. Full Bend,
optional and root Rust suites were skipped for the documentation
change. The infinite-play obligation remains open.
