# Complete offers recovered from a capped source

The 172 complete three-piece groups retained by the capped phase-zero run in
[CLEARING-PREDECESSORS.md](CLEARING-PREDECESSORS.md) are now materialized and
independently accepted. The compact source contains 613 rows: 172 parents and
441 reachable older dependencies. Every row passes the unchanged full suffix
bank checker, including actual transitions, per-root compiled exact acceptance,
SQL terminal membership, raw-byte index reconstruction and both leaf controls.
The original offers and child-row bindings are independently checked.

Only 137 parent states are new; the other 35 parents and all dependencies were
already known. An independently reconstructed old-first union therefore has
**122,838 distinct complete states in 967 sources**, with zero overlap against
the 49,744 target-specific checked negative facts. These are conditional finite
return programs. They imply neither initial reachability nor target safety.

The new rank-three parents have occupied-cell phase eight. An actual empty-board
first-bag prefix with four placements has phase six, so these additions cannot
supply its rank-three entry cut. No redundant initial-search rerun is claimed.
The matched phase-two C boundary cohort nevertheless remains fully accounted:
245 queries over 35 roots and seven pieces, four workers, all UNKNOWN, no caps
or provisional positive rows. It uses 38,784,430 actual Game calls in 102.93
observed seconds across the cohort. Each command retains the existing 16-million
call and 50-wall-second limits. Component RSS is 84,180,992–89,538,560 bytes;
this is no aggregate memory bound or measured performance improvement.

## Retained evidence

All artifacts are ignored under `artifacts/c-partial-offer-harvest/`:

- `materialize.py`, source `report.json`, `nodes.bin` and `checked/report.json`;
- `merge.py`, `combined/inputs.json`, the reconstructed database and catalog;
- `phase2-cut3/summary.json` and every query report/spool;
- `audit.py` and `audit.json`, which check source/offer/receipt bindings, the
  exact union and negative disjointness, cohort coverage and frozen identities.

| Identity | SHA-256 |
|---|---|
| Compact source | `2f51e82b532f12b432d29972d832b89ad3ca880703c2236b95534b3663e97563` |
| Complete source receipt | `7a2468dbb94da057327adf034ccd5e99f193ada80e875e089046b122ad506b14` |
| Union database | `b7a45e3fa2c182ab567da9bfe7e08ea61b89b5284d5a5511f4146d24b9c3990b` |
| Union catalog | `8f21032ee53e5f1775394c167be85b42111f6419fb4b699a2cecef7abfc3dc0b` |
| Final audit source | `5021e49246903485cddded14de2e47ae3a71c9734f64dff868dfcbbc77013cd9` |

Game, generic proofs, verifier, native adapter and vendor files are unchanged.
C remains the same 730-state candidate, database SHA `c42611222eb76a4985bdbc0d5b4e4dc088b117f0eafdb5986802f090c1d7efba`;
the selected checkpoint remains `7d79aba455dfc22a5e035942e6a703f1edee1275105b262dc083a6445135f809`.
The preceding default suite covers unchanged code: 115 public and 27 example
laws, 34 core/75 specification mutations and 26 negatives. It is not rerun for
this evidence-only documentation increment. Kernel, external, GPU, root Cargo
and merge gates remain unrun. RULES, PERFORMANCE and the root guide need no
change because no rule, runtime or shared workflow changes here. Full initial
coverage, complete boundary continuations and safe closure remain open.
