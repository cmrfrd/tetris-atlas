# Uniform eight-row endpoint family: open closure search

A fresh entry program and bounded continuation search now use the same endpoint
contract throughout: exhausted bag, height <=8, and each fixed five-column half
with cells <=40 and deficit <=20. Deficit is five times maximum column height
minus physical cells. The actual game remains twenty rows by ten columns, with
all canonical placements and row clears. There is no mid-bag height restriction.
This family is a proposed invariant, not an established safe set.

The later [continuation follow-up](CONTINUATION-FOLLOWUP.md) adds three checked
programs, records the current 34-program checkpoint and retains failed probes.
The counts below describe the preserved earlier snapshot.

## Entry and reuse

The tighter empty-board program from `PARENT-REPAIR.md` is now the selected entry.
It has 1,943 distinct first-bag endpoints, all satisfying this uniform contract.
It retains p0, p1 and p2 from that experiment, whose checked programs are replayed
again before reuse. The old p3 root has half-deficit twenty-one and is absent
from the new entry's census; its accepted program and old checkpoints remain
preserved. This is a changed entry/family, not a negative or losing-state
exclusion. No prior negative search results are imported.

The fresh queue starts with four checked finite programs, 4,399 open obligations
and only actual complete states reached from the new entry. Keys retain all
eleven U32 words, including the bag. The entry key has bag 127; every macro
endpoint has exhausted bag zero. All future draws still alternate with player
responses at individual pieces; no move can depend on a later draw.

## Bounded parallel continuation search

Four workers rotate through occupied-cell phases 6,4,2,0,8 twice, expanding
forty distinct roots. Seven-placement queries have sixteen-million-tick budgets,
fresh power-sixteen caches, eight MiB emitted-byte caps, sixty wall seconds per
command and GPU off. SQLite has an eight MiB page cache and file-backed temporary
storage; the queue caps admission at 150,000 states. These component/work caps
do not constitute a measured hard pipeline RSS limit.

Twenty-five new finite programs pass actual Game replay, unchanged canonical
compiled pure Bend checking at Boundary(8), an independent all-row deficit-twenty
audit, and complete root-reachable endpoint extraction/census. Fifteen searches
exhaust exactly sixteen million ticks and stay UNKNOWN. One unresolved root per
phase receives a separate bounded fourteen-placement / sixty-four-million-tick
query with a fresh cache; all five exhaust their budgets too. Bounded duration
does not imply every path takes fourteen placements, and no successful mixed-
duration program is obtained here. Every installed program still lasts seven
placements, covering every ordering of its next bag.

The first checkpoint has 29 READY / 23,105 NEEDS / 15 UNKNOWN states, 23,438 exact
endpoint/duration edges and all five cell phases. It remains intact at
`artifacts/pressure-eight-closure/work.sqlite`, SHA-256
`776cb76dd6627d25ced324de5766cca406b4a14127d8f67226d18b2273bbcc54`.

## Alternative move ordering

A private producer copy changes only candidate scoring, from
`10*sum + 120*holes + 3*rough + 7*maximum` to
`10*sum + 40*holes + 8*rough + 64*maximum`. It favors lower, flatter intermediate
boards while allowing more holes. The Game, target, legal-action space, cache
lifetime and resource-exhaustion semantics are unchanged. No branch is refused
because of its score. Relative to public sources, this private copy changes
only `Rules/Return.bend` (the previously introduced endpoint predicate) and
`research/NativeSearch.bend` (this scoring expression).

Fresh seven-placement / sixteen-million-tick queries run on the same five roots
that exhausted the longer baseline retry, plus an empty-board control. Two of
the five roots produce independently checked returns; three stay UNKNOWN. Both
positives pass the complete canonical/strict-target/extraction/census chain.
The alternate empty control also checks, with 2,703 endpoints, but is not
installed: retaining the selected 1,943-endpoint entry fixes the comparison.

Only the two newly solved root programs are added to a copied checkpoint.
The producer binary and NativeSearch source hash are recorded per accepted
program origin; all use the same actual Game and target. This demonstrates a
productive ordering choice on two exact roots, not a general throughput gain,
universal ordering improvement or proof that the other roots lose. Across the
two experiments there are 51 searches: forty first queries, five longer retries,
five alternate-root probes and the alternate empty control. The merged queue's
legacy `queries` field is 47 ledger entries: 45 baseline attempts plus two
positive imports. The other alternate outcomes remain in their separate report.

## Audited checkpoint before follow-up

The pre-follow-up candidate is
`artifacts/pressure-eight-closure/mixed-order/work.sqlite`, SHA-256
`a8ea9d14c7e3277b623edee38858c2adc5802083b3f194427f49138ec3e5b2ed`.
It has 26,012 complete states, 31 checked finite programs, 25,981 open
obligations, 26,313 exact endpoint/duration edges and zero exclusions. The
database occupies 9,654,272 bytes. These are observed artifact sizes, not a
bound on a future closed certificate.

| Cell phase | READY | NEEDS | UNKNOWN |
|---|---:|---:|---:|
| 0 | 7 | 3,930 | 2 |
| 2 | 4 | 6,419 | 4 |
| 4 | 7 | 2,290 | 1 |
| 6 | 4 | 6,486 | 4 |
| 8 | 9 | 6,843 | 2 |

Only four original initial endpoints are continued; the other 1,939 remain
NEEDS. Deeper represented states account for the other READY programs. This is
not complete initial two-bag coverage or a replacement for the earlier complete
finite-entry results under different targets. Adding checked programs also
introduces successors, so a larger frontier is not itself convergence or a
measure of proof quality. Full initial entry into a *safe* set still depends
on establishing closure, which is missing.

## Audits, controls and remaining work

Independent audits reconstruct every selected program's exact census edges and
complete state union, compare both set differences, check phase/duration,
admission, latest retry labels and program identities, and check all represented
states are reachable from actual init. Every READY component gets fresh actual-
game/pressure replay against its bound canonical compiled-Bend receipt. The
merged audit passes for all thirty-one programs; the twenty historical UNKNOWN
results in its ledger remain retained. Three further alternate UNKNOWN results
are preserved outside that merged ledger. None is cached as a negative fact.

Both checkpoint auditors reject omitted edges, omitted pending states and forged
CLOSED labels. The altered copies have updated database hashes, counts and
phase summaries; the semantic checks supply the rejections. The fixed target's
earlier independent predicate and canonical-valid/strict-invalid controls remain
applicable. Private alternate producer typechecking/build and all positive
replays pass. `make test-native-return` passes again on the unchanged canonical
native lane, including bounded, parallel, typed and disk-frontier controls.
This regression gate is distinct from the variant's actual positive replay.

No public Bend game/proof/native/checker or Rust source changes. The ordinary
root suite at `363d45d6` remains applicable (107 public laws, 24 examples,
34 core / 59 spec mutants and 22 negatives); it is not redundantly rerun here.
Optional BendTT, external lawcheck/statechart, GPU and root Cargo/merge gates
remain unrun. The root/scoped guides, RULES.md, PARENT-REPAIR.md and native/frontier
guides were reviewed; public interfaces and required workflows need no change.
No dependency or toolchain was added. The manifest under
`artifacts/pressure-eight-closure/` binds sources, controls and all checkpoints;
all older pressure and original global worklists remain unchanged.

Next work must resolve the actual reachable obligations or repair the policies
that produce them, with every legal draw and all bag phases retained. The two
extra programs show why a resource UNKNOWN must stay open. Neither this fixed
family nor the current partial policy establishes infinite play.
