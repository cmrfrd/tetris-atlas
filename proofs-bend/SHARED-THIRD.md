# Three complete third-bag handoffs in the compact opening

The [compact opening](COMPACT-OPENING.md) now reaches four boards
with checked continuations for every second- and third-bag
order. They account for **411 of the 5,040 first-bag orders**.
The revised online policy preserves all **25,401,600** two-bag
orders from empty. It has a full third-bag continuation for
**4,467,628** two-bag prefixes, covering 22,516,845,120 ordered
triples. Universal third-bag coverage and safe closure remain open.

## Verify the three additional handoffs

Rank incomplete first-bag boundaries by incoming first-bag orders
per distinct unchecked second-bag destination. For six selected
programs, keep their first five moves fixed and try the two-move
fold at terminal heights four, six and eight. The fold prefers a
known continuation wherever possible and groups legal choices by
exact terminal board. It uses a 128-entry singleton cache and up
to 128 retained offers per draw obligation. Twelve alternatives
pass the compiled Bend checker, strict pressure checking and
independent replay. Six height-four alternatives have a draw
obligation with no legal offer under the fixed five-move prefix.

Select three alternatives by incoming weight per newly required
exact destination after accounting for destinations already
selected in the batch. All three use height six. The 1,010
unchecked destinations happen to be distinct across the three
selected sets.

| First-bag orders reaching the start | Original second-bag endpoints | Folded endpoints | New third-bag programs |
|---:|---:|---:|---:|
| 101 | 561 | 292 | 244 |
| 64 | 547 | 303 | 261 |
| 117 | 1,041 | 568 | 505 |

Every new program passes compiled Bend, strict pressure replay
and independent replay of all 5,040 third-bag orders. For each
second-bag replacement, paired replay matches the first five
moves and exact endpoint multiplicities for all orders.
Compiled Bend accepts each replacement against its exact
continuation catalog. Removing a reached leaf or changing the
terminal bag makes it reject.

## Rebuild the weighted frontier

Each replacement is chosen from the exact first-bag boundary.
The three replacements preserve third-bag coverage for every
previously covered pair through those boards. The other 641
second-bag programs and all their edges compare equal to the
previous frontier. Adding the new program bank increases
coverage by 381,833 two-bag prefixes before installing any
replacement. Installing the three replacements adds another
832,485. The rebuilt frontier has 367,255 distinct second-bag
boards, including 1,898 with checked full third-bag programs.

The prior 129-order handoff and the three additional handoffs
cover every continuation after 411 first-bag orders, accounting
for 10,440,057,600 ordered triples. The full 4,467,628-prefix
count also includes covered individual second-bag orders at
other first-bag boundaries.

The [previous closure menu](COMPACT-OPENING.md) plus the 1,010
new programs and three replacements has 6,212 options over
5,242 distinct starts. The greatest-fixed-point computation
shrinks to seven starts and then to zero. No phase-four or
phase-six option has all of its destinations in the initial
candidate. Among the recorded options, the fewest distinct
outside destinations is 429 for phase four and 241 for phase
six. These are counts for the recorded menu.

## Resource use and receipts

The raw table bytes for the 1,010 new programs total 386,629,984.
Streaming them into a gzip-compressed tar archive produces
58,866,907 bytes. Reading the archive sequentially verifies
the SHA-256 of every table against its accepted report. The
archive covers policy tables. The original reports and replay
receipts remain in their job directories.

The four-worker continuation run took 186.6 seconds and peaked
at 85 MiB per observed command. The tail search peaked at
416 MiB per observed command. The weighted SQLite rebuild took
2.7 seconds with peak RSS of 92 MiB. Its page caches are 8 MiB
per database, memory mapping is disabled and temporary storage
is file-backed.

The local inputs, scripts and receipts are under
`artifacts/shared-third/`. The rebuilt frontier SHA-256 is
`e3e6e0bb373cc74e033d5782f3bd40e9307796c791634e3aff6756f72fc8368b`.
The focused checks passed. This changes no maintained Bend code
or build gates. The full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped.


[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) uses this menu to
verify complete handoffs at the two absent phases and rechecks
closure.
