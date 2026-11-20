# Five-bag return witnesses

The ordinary Bend checker accepts two concrete 35-piece successful traces from
`Game.init()` to `State{empty(), 0}`, each clearing 14 lines. The orders are:

- `O I S Z T L J`, repeated five times.
- `J L T Z S I O`, repeated five times.

`Rules/FiveBag.bend` stores every draw, rotation, column, successor board/mask
and returned line count. `Examples/FiveBag.bend` checks every step against actual
`Game.draw` and `Game.play`. `five_bag_return_exists` exposes an existential
witness. These are Bend proof sources; no JS search code supplies proof terms.
The final state differs from init: its bag is exhausted, and refills on the next
draw. Whole-state equality is not asserted.

The board-cell counts at complete-bag boundaries show five phases:

| Bags played | Canonical order | Reverse order | Cells modulo ten |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 1 | 18 | 8 | 8 |
| 2 | 16 | 16 | 6 |
| 3 | 14 | 14 | 4 |
| 4 | 12 | 12 | 2 |
| 5 | 0 | 0 | 0 |

This makes the necessary five-bag return counting bound attainable for these
fixed orders.

## Unbounded repetition for two fixed streams

`fixed_order_unbounded_play` proves that the same 70-entry visible-turn table
successfully executes `n` repetitions of either 35-record block for every
natural `n`, playing exactly `35*n` pieces and clearing exactly `14*n` lines.
The selected order is held fixed throughout the run. Arbitrary switching between
orders, and other bag permutations, are outside this theorem.

`Policy.Follows` requires every actual policy advance to be
`Some{Played{recorded_state, recorded_lines}}`; unavailable draws cannot satisfy
a step. For zero repetitions the endpoint is init. For positive repetitions it
is an empty exhausted board. Subsequent blocks use the actual automatic refill,
with no state reset. The policy receives only the visible turn and is independent
of the mode and repetition count. It therefore supplies compatible successful
executions of arbitrary length for these two periodic streams.

Follows checks policy-produced states and line counts. The finite GameHistory
witnesses separately check the stored rotation/column fields. Reusable data
certificates hold a nonempty checked period, and generic structural induction
composes it, keeping all proof terms within the ordinary checker budget.
This remains separate from the project's all-order survival goal.

## The seed family fails online closure

The union of the two traces has 70 distinct complete states, including init.
The 70 visible-turn/action entries form a candidate lookup table. The ordinary
checker proves both that its closed-set checker rejects and that even the
existential controllable predecessor rejects this node family at init.
The initial I draw leaves mask 125, absent from these nodes; no placement can
return that complete successor to this exact family. This rejects the candidate
family, not safe I play or a larger Atlas.

A negative control rejects the false claim that this fixed-order table is a
universal closed policy. No M2/M3 witness is supplied. Larger candidate families
must cover alternative bag orders and retain exact successor bag membership.

## Reproduce the bounded search

From the worktree root:

```sh
make -C proofs-bend research-cycle
```

The pinned Bun 1.3.9 driver compiles and calls the actual Bend JS game module.
It keeps a beam of 5,000 distinct board/mask states, tries all unique shape
orientations and width-valid columns, and scores height/holes/roughness/maximum
height with weights 10/120/3/7. This is offline search for a supplied fixed future
order. It is not an online strategy or a proof gate. The JS controller remains
outside every Bend proof dependency closure.

JSON reports, per-step logs, compiled JS, rejected attempts and source identities
stay in ignored `artifacts/five-bag-search/`. Reports include the game/search/
compiled-engine SHA-256 values, toolchain, runtime, order, beam width, weights,
transition count and the complete candidate trace. New candidates require Bend
rechecking; search success alone supplies no theorem.

Retained runs tried canonical width 600 (10 cells left), canonical width 5,000
(empty return), `O I T L J S Z` at width 5,000 (10 cells left), and reverse width
5,000 (empty return). The successful searches evaluated 3,796,980 and 3,580,256
transitions respectively. These are bounded outcomes, not impossibility results
for rejected orders/widths. Timings from concurrent search runs are not standalone
kernel performance measurements; `PERFORMANCE.md` remains the performance source.
