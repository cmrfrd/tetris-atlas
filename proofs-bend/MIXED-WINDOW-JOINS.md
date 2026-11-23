# Complete retained mixed joins and literal Bend witnesses

All nine masks left open by [REFLECTION-TARGET.md](REFLECTION-TARGET.md) now have
complete bounded window/bucket joins over their frozen retained offers. Together
with the earlier twelve masks, this completes all 21 two-piece masks for that
retained input. It adds **54 independently accepted conditional parent states**,
bringing the mixed additions to 104. It does not prove inverse completeness.

All 54 new states also have **ordinary Bend literal program witnesses**, not only
compiled-verifier receipts. The subsequent 287-query boundary sweep still finds
only the known J response. R remains an uncertified candidate; all-seven safe
closure and guaranteed entry from actual empty init remain open.

## Bounded parallel construction

The frozen input has 58 source databases and 4,971,456 original offers.
190 commands read at most 32,768 offers each and emit at most 65,536 fixed
76-byte records in original and reflected lanes. Their 9,942,912 records
route to sixteen buckets per mask using a SHA-256 prefix of all eleven full U32
state words. SQL equality retains the complete 44-byte key; routing collisions
only share a bucket. Output file handles are evicted before exceeding eight.

All 190 windows are independently reconstructed from their actual ordered raw
inputs. Both lanes, every record field, part digest, parent bucket and exact
source/window coverage are checked. No missing window may reach the join stage.
Raw offers remain untrusted; routing does not admit a winning state.

All 144 joins complete below their unchanged input/retained-offer limits. Inputs
range from 20,459 to 167,788 records per command, below
262,144. Duplicate choices use the smallest `(lane, source ID, source ordinal)`
priority, preserving originals first. Independent audits rebuild raw relations
and choose duplicates with SQL window functions, then compare full tuples and
complete parent groups in both directions. Every new group uses both lanes.

| Remaining pieces | New accepted parents |
|---|---:|
| O/T | 2 |
| I/T | 0 |
| O/L, O/J | 0 each |
| I/L, I/J | 3 each |
| T/L, T/J | 22 each |
| L/J | 2 |

Requests partition every new group exactly once. Thirty-four bounded copies emit
159 physical rows, including 105 rank-one dependencies. Every generated,
imported, partial or unused row counts against 65,536. Fresh actual draw/play
checks bind all root moves to complete original child states and reported line
counts, using 216 explicit Game entry calls.

All stored rows pass the unchanged full acceptance wrapper: actual replay,
per-root compiled exact Bend acceptance, both full leaf controls, independent
SQL terminal membership and raw index reconstruction. There are 34 complete
range receipts, 426 raw replay calls and a 963-call canonical upper bound.
These counts use their respective checkers' recorded work units.

## Direct ordinary Bend verification

`artifacts/c-mixed-window-joins/literal/` contains 34 small pure Bend data/law/proof
entries. Each proof applies the existing [DAG soundness theorem](Proofs/ReturnDag.bend)
to its literal nodes, start and leaf family, with the checker reducing the actual
DAG acceptance claim. Every one of the 54 existence claims passes the ordinary
Bend checker under **ten CPU / sixty wall seconds per entry**. No proof limit,
model, compiler or generic theorem is changed.

A representative command from the repository root is:

```sh
python3 proofs-bend/scripts/check.py \
  artifacts/c-mixed-window-joins/literal/proofs/s000.bend --check-only
```

The statement is `Program(local_target, literal_start, 2)`: an actual nonempty
online response tree bounded by two placements. Starts have two remaining pieces
and every listed target has bag zero, so these particular successful branches
use both pieces. All legal next draws are covered; moves precede later draws.
The targets are exact small literal leaf families. Their inclusion in external R
is separately checked with complete-word guards and exact SQL; no foreign effect
or SQLite implementation enters the Bend proof closure.

A fresh blind reviewer read all 34 stripped statement files and pure helpers
before proofs were filled. Its back-translation matches those contracts. Exact
binding compares every state, move, reference, root, leaf and reviewed digest
against the accepted binary sources and final proof entries. The statements
assert existence; they do not assert host-decoder or serialized-policy equality.
The statements require no shared memoryless policy and assert no safe closure.

Of the new parents, 46 satisfy collective row coverage and 8 are globally
gapped. The gapped raw starts cannot occur on successful histories from actual
init, by the established [history invariant](OCCUPIED-HISTORY.md). Their
conditional finite return programs remain valid facts and are preserved.
Initial reachability of the other parents is not established. The literal
proofs introduce no universal state-family or infinite-play theorem.

## Actual boundary result

The old-first index adds exactly 54 facts, reaching **2,431,638 facts /
1,819 sources**. Every prior source ID and index choice remains. Raw and receipt-
index unions agree in both directions. A new four-MiB prefilter is tied to this
immutable database; independent Python checks every member and 10,000 finite
differential cases. Possible hits still require exact full-key SQL.

All 41 accepted T24 terminal boards are queried for all seven next pieces with
the unchanged producer, four-million discovery allowance, 32,768-entry memo,
two-piece suffix cut and 65,536 combined positive-row cap. **All 287 finish
without a cutoff, and only the existing J12 response is found.** The cohort uses
766,839,960 discovery Game calls in 336.699 observed seconds. Fresh complete
actual-origin, all-720-order replay, exact SQL admission, canonical Bend acceptance
and both full controls pass for that J program. The other 286 misses remain
UNKNOWN for unrestricted return, another target or a longer horizon.

No checkpoint is installed. Neither a valid partial-bag witness nor a finished
fixed-cut search establishes all-seven boundary coverage or target safety.

## Controls, identities and remaining work

Positive baselines precede rebound wrong-routing, missing-window, wrong-duplicate
relation, wrong-line and missing-available-response rejection controls. A reduced
input cap leaves a join UNKNOWN; a one-row materializer charges one unused
import and admits no parent. Final-bank one-call/one-row queries stay UNKNOWN,
and a stale filter rejects. The known J control reproduces its old action,
certificate bytes and Game-call count. Ordinary Bend also rejects mutated
available responses, terminal bag masks and root ranks.

The initial merger used the generic one-MiB report reader for a catalog whose
existing limit is two MiB. It is corrected with a separate bounded catalog read,
and a fresh `combined-v2/` output is written. The failed empty `combined/`
output and logs remain preserved. A
control-output name collision is corrected with a separate query-control folder.
No data is deleted and no theorem, limit or certificate requirement is weakened.

The final audit passes, SHA-256
`e7067c480bb375fc2cbe963369c1e4e97c79677022a59c2ae572aeebb7b41828`.
It checks every source/window/bucket/request/row/receipt and the literal witness
bindings. The unchanged C/R targets, selected checkpoint, prior witnesses and
public Game/proof sources retain their earlier identities.

- Final index: `d3681ef9db6b4de734c9f8c624357775877226a7b1b53b2f1befa49f962a7a3d`.
- Final catalog: `34dbc7a5bf1793dc9b0c3aa201f104b2cf96ca82b968743ae3d6797790382f47`.
- Literal proof audit: `59ac04d581fd031d3f7ab36cd0e3eb515fbccfd52e2c6c397cdcdf9d7e730605`.

Observed routing/join/origin command RSS is 29,638,656–48,136,192 bytes;
source-range checker RSS is 45,088,768–53,215,232; query RSS is
63,127,552–146,391,040. These are component observations, not hard or aggregate
memory bounds. SQL caches remain eight MiB with no mmap and file temporaries;
at most four actual Game workers run across cohorts. No speedup is claimed.

The pinned Bend skill and repository proof workflow were used. The unchanged
public ordinary suite passed on `73d4f242` (132 general / 32 example laws,
133 mutations, 32 negatives); its source pins are rechecked rather than rerunning
it for private certificate data. The 54 new ordinary literal witnesses are
checked separately. BendTT kernel, external lawcheck/bend-falsify/statechart,
native/SQLite/JS-Wasm/GPU, formal Rust/host/backend correspondence and root
Cargo/merge gates remain unrun/open. No dependency or accepted backend changes.
Root, RULES, PERFORMANCE and SQLITE guides were reviewed; their contracts
remain unchanged.

Further unchanged-cut predecessor propagation would mostly reschedule the same
retained basis. The next useful proof work is inverse row reconstruction and
complete geometric/action coverage, or independently checked unrestricted
current-bag obstructions; a changed strategy/target/horizon is another distinct
experiment. The original nonempty safe-closure and universal empty-init entry
goal remains active. Generated sources, data, logs and receipts are retained
under ignored `artifacts/c-mixed-window-joins/`.

The complete experiment manifest covers 7,076 files / 3,598,663,535 bytes,
SHA-256 `a74dc580c52a68521c38582ac1179208876e3f42bc417d2d2ea3a52f5195b8bc`.
