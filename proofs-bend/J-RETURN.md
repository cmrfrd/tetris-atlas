# A literal reachable three-piece return witness

`Examples/JReturn.bend` establishes two concrete results with the ordinary
pinned Bend checker: J4/O1/I10/S7 is an actual four-placement history from init,
and the captured state has an online return policy for every ordering of its
remaining Z/T/L pieces. The eight-node literal graph ends in three explicitly
listed exhausted boards. These are six first-bag orders with the same fixed
four-piece prefix, not all 720 J-first orders or a safe closed family.

Move codes retain `10 * rotation + column`, with rotation indices 0/1/2/3
denoting R0/R90/R180/R270. The actual prefix is:

| Draw | Move | Remaining mask | Reported lines |
|---|---|---:|---:|
| J | R0, column 4 | 63 | 0 |
| O | R0, column 1 | 62 | 0 |
| I | R90, column 0 | 60 | 0 |
| S | R0, column 7 | 56 | 0 |

The final column words are `(15,3,3,0,3,1,1,1,3,2)`. Mask 56 admits exactly
Z, T and L. `captured_j_prefix_reaches` inhabits the actual `History.GameHistory`
predicate, requiring four exact draw/play `Played` equalities, each recorded
complete successor and zero line count, then final state equality. It starts
at the real empty `Game.init()` with mask 127; there is no origin substitution.

`captured_j_suffix_accepted` proves literal exact `ReturnDag.accepts` equals
True at root eight, rank three, against a three-state literal Atlas. Every
available response has an actual successful exact successor; the stored move
is chosen for the current piece before later draws. Unavailable pieces have
sentinels, references point to older rows of one lower rank, and all terminal
states are valid, exhausted exact members of that small Atlas. Applying the
existing generic graph-soundness theorem supplies a nonempty finite checked
ReturnTree; this example does not introduce a new generic theorem.

The suffix acceptance interface discards `Played.lines`: this law makes no
explicit line-count claim about its suffix. Its three target boards have
column words:

```text
(7,1,3,3,1,1,7,7,3,0)
(7,1,3,3,3,3,3,3,3,0)
(7,1,3,7,7,3,3,1,1,0)
```

The prefix and suffix statements received separate blind back-translations
before their proofs. Reviews expanded their actual predicates, engine helpers
and pinned Base, without reading proof terms or producer intentions. The
statements assert neither a response after target refill nor closure, arbitrary
initial entry, infinite play or Rust correspondence. The proof data lives in
the pure Bend module; binary decoding is not needed to state or ordinary-check
this particular literal witness. A kernel verdict remains unrun.

## Recovery and independent computational checks

The earlier rank-two-cut initial J search remained UNKNOWN but emitted one
positive provisional rank-three row. A fresh fifty-wall-second bounded rerun
records its recursion prefix and reproduces the exact original spool and
3,760,976 Game calls. The original tagged spool remains unchanged. Projection
copies its reachable dependencies using the original 963-source catalog and
the existing shared 65,536-positive-row/eight-source-FD bounds.

Independent actual-prefix replay, all thirteen stored edges, all six suffix
orders, all three full-word SQL C leaves and canonical **exact** compiled Bend
acceptance pass. Full removed-leaf/wrong-bag controls and a rebound forged-prefix
control reject. The public multi-root verifier also checks every projected row
separately and reconstructs its eight-state index. Seven states were already
in the preceding bank; this supplies one new distinct conditional root. The
source initial J search remains UNKNOWN, and the selected boundary checkpoint
is not changed by accepting this suffix.

All evidence stays under ignored `artifacts/c-clearing-predecessors/`, including
the frozen claims and dependency hashes, original spool/report bindings,
projection, independent acceptance receipts, and typed-literal comparison.
The eight-row table SHA-256 is
`6851c40e27b6cfaefa5c690d027e32695ac116cdac8b3c9499feb4e6b139e012`.
Full computational acceptance receipt SHA-256 is
`0aa245c16849d09a21e5278e67abacbc49ce3c7aecee7106c75c6e06f06f1e53`.

## Validation and next obligation

The focused literal module and complete default `make test` suite pass ordinary
checking under the unchanged ten CPU/sixty wall limits.
It covers the new literal module through `PROOF.bend`, with three new rejection
controls: wrong first suffix response, wrong target leaf and wrong first prefix
drop. The prior `graph-forget-older-rows` entry duplicated existing
`dag-skip-older`; this change removes the duplicate while retaining the same
older-row proof protection. There are 115 public laws plus 27 example laws,
34 core and 75 certificate/spec mutations, and 26 default negative controls.

Game, ReturnDag, generic proof implementations, native/vendor/adapter sources
and pins are unchanged. Native integration, optional kernel/lawcheck/statechart/
external/GPU and root Cargo/merge gates are not run. No production performance
change or hard memory bound is claimed. Root guidance and `PERFORMANCE.md`
need no edit for this proof-only witness. Full initial-piece coverage and safe
target closure remain the next survival obligations.

[CLEARING-PREDECESSORS.md](CLEARING-PREDECESSORS.md) records the separate
clearing-source expansion and fresh initial/boundary regressions; it retains
the source initial J UNKNOWN.
