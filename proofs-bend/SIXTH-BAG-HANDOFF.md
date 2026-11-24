# Extend the compact fourth-bag handoff through bag six

## Rebuild closure with the recent policies

Reproduce the [8,077-option audit](PHASE-CLOSURE-GAPS.md)
from its endpoint receipts. Admit the recent fourth- and
fifth-bag options, including the reflected programs, the
forward fold and the checked second- and third-bag redirects.
Use exact exhausted-board keys and deduplicate options by
start, table digest and root.

The enlarged menu contains **8,461 options at 7,477 starts**.
Of these, 33 options have all their endpoints in the menu.
They retain 30 starts after one round, including all 17
fourth-bag targets. The next round removes every start.
This audits the recorded options. Arbitrary additional
placement policies remain outside its scope.

The streaming audit keeps an endpoint list only when all
its destinations are in the full candidate. The audit
took 24.1 seconds and peaked at 40 MiB. Its artifacts are
under `artifacts/closure-new-handoffs/`.

## Complete the sixth bag after the two-board fourth-bag handoff

The compact fourth-bag policy at `00000300030307010303`
has only two fifth-bag starts. Under the checked opening
it is reached after 54,782 three-bag prefixes. To extend
this route, fold the last two moves of each fifth-bag
policy toward the 599 existing phase-zero starts.
Independent paired replay checks all 5,040 orders for
each alternative and preserves every choice through the
first five moves.

| Fifth-bag start | Original destinations | Folded destinations | Already checked | Newly required |
|---|---:|---:|---:|---:|
| `00030101010103030101` | 973 | 515 | 33 | 482 |
| `03000101010103030101` | 1,703 | 882 | 19 | 863 |

The two folded programs use terminal heights six and
four, respectively. The height-three trials have a draw
with no offer under the fixed prefix. The second start's
height-six trial reaches the offer cap. The two missing
sets share three boards and require 1,342 distinct new
sixth-bag programs.

All 1,342 programs pass compiled Bend, pressure checking
and independent replay of every bag order. Compiled Bend
accepts both folded fifth bags against their complete
sixth-bag catalogs. Each handoff rejects a removed reached
leaf and the wrong terminal bag.

Composing the exact fourth bag with these two fifth- and
sixth-bag handoffs verifies every order of bags four through
six after **54,782 three-bag prefixes** from empty. This
covers **7,013,414,274,048,000 six-bag orders** under the
audited opening. The fold peaked at 527 MiB per command.
The eight-worker continuation batch took 254.8 seconds.
It peaked at 84 MiB per observed command. The two exact
compiled handoff checks peaked at 119 MiB per command.

## Recheck closure with the sixth-bag programs

The final menu contains **9,805 options at 8,819 starts**.
Closure pruning retains 32 starts in round one, then one
in round two, then none. The sole second-round survivor is
the reached compact fourth-bag board above. Its two fifth-bag
starts each have all destinations checked for another bag.
However, neither folded fifth bag reaches a phase-zero
board that survives the first pruning round. The new
handoffs extend finite survival and leave safe closure open.

The final streaming audit peaked at 40 MiB. The artifacts
were checked at source revision `fa1883df`. The delivery
digest is
`4a0c2894301f5cbdfa87b55fb536fff65f886e820211a716434fa82ae31bf351`.
Focused checks passed. The full Bend, optional and Rust
suites were skipped for this documentation-only change.


[PHASE-ZERO-EXITS.md](PHASE-ZERO-EXITS.md) verifies a further
all-order handoff at one reached phase-zero board and
partial seventh-bag coverage at another.
