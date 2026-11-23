# First accepted initial-T response into the C candidate

From actual empty init, when the first piece is **T**, the checked response plays
move **27** and returns to C for **all 720 orders of the remaining six pieces**.
Move 27 is canonical rotation index two, column seven. The first move is committed
before the second draw. Each later response depends on the current complete
state and observed piece, with no future preview or hold.

This completes one of the seven initial-piece cases. C remains the same exact
730-board **uncertified candidate**. The other six initial cases and certified
policy closure remain open; this is not an infinite-play result.

## Construct the compatible second-piece responses

[C-PARENT-FIVE.md](C-PARENT-FIVE.md) supplied complete T/O five-piece continuations.
The new producer profiles all 128 distinct legal second-drop states after T27,
using 25,841 Game calls. It scans all forty third-placement codes for each
remaining current piece against the identified bank. These finite profiles rank
discovery; missing bank hits are not unrestricted C-return exclusions.

O, I and Z already have parent choices with all five bank interfaces. The strongest
S, L and J choices leave seven parent/draw gaps. A frozen 162-candidate selection
runs 47 attempts: five complete four-piece continuations pass, 42 remain UNKNOWN
without reaching their cap, and 115 queued alternatives are skipped after full
acceptance. Each success passes actual-init prefix binding, every row, all 24
future orders, exact C SQL admission, canonical compiled Bend acceptance and both
full leaf-removal/wrong-bag rejection controls. The batch uses 5,635,769 calls
in 3.68 seconds. This completes the selected O/I/S/Z/L parents; the initially
selected J move 4 still lacks O and S responses.

A separate positive bank reaches 906 sources / 8,787 facts and passes complete
eligibility/index checking before reuse. A fresh J-only profile enumerates all
34 distinct J-second states in 6,841 calls. Two alternative J choices, moves 3
and 13, each have an O interface already. Their eight remaining gaps produce
170 candidates. Ninety attempts run: five complete C4 continuations pass, 85
remain UNKNOWN without hitting their cap, and 80 alternatives are skipped after
acceptance. These 9,586,901 calls take 5.99 seconds. The J3 parent now has all five
responses. J13 is still incomplete; it is not needed by the accepted composition.
A separate 911-source / 8,804-fact bank passes complete checking before composition.

The selected second moves are fixed by the observed second piece:

| Second piece | O | I | S | Z | L | J |
|---|---:|---:|---:|---:|---:|---:|
| Move code | 0 | 3 | 5 | 16 | 3 | 3 |

Each parent then selects a move for every possible observed third piece into a
checked four-piece continuation. These earlier choices are compatible across all
later draws; selecting different first/second moves after inspecting later pieces
would not satisfy this graph.

## Complete 720-order acceptance and controls

Composition binds the exact bank/catalog and parent choices, replays each
selected Game interface, creates six five-piece rows and one six-piece root, and
projects their complete reachable dependency graph. Every imported source and
row is bound to its immutable table identity. The result has **419 stored rows**,
835 stored Game edges and **65 distinct exhausted-bag C endpoints**. Its fixed
104-byte records occupy 43,576 bytes. Producer replay uses 872 Game calls.

Separate acceptance verifies the actual T27 move from `Game.init()`, every stored
row, **all 720 future orders**, complete root reachability, full-word SQL membership
of every actual leaf in C and canonical compiled Bend acceptance against the
exact leaf Atlas. Both full removal and wrong-bag controls reject. A forged but
legal first move, T26, rejects against the unchanged claimed successor. A separate
canonical mutation check accepts the original graph, then rejects deletion of
its available O branch at the root against the same leaf Atlas.

The final program and receipts are in `artifacts/c-t-composition/entry/`.
Certificate table SHA-256:
`a972b8f245b0f51b5db977658bc63b8935f18590add7724713078d829cc0bf7f`.
This is complete finite compiled-Game/host acceptance, not a new literal or
kernel-verified Bend proof term or formal backend theorem.

The graph contains 201 states outside fixed U4, possibly overlapping other later
extensions. Old corpus exclusions do not transfer to the enlarged union without
fresh complete all-move coverage and checking.

## Reuse and remaining obligations

Adding this accepted subgame to a separate bank yields **912 source tables /
8,810 exact facts**, six more facts than the 911-source bank. Complete independent
eligibility/index checking replays **3,960,406 selected Game edges** over 2,163,590
reachable rows and checks 19,535 eligible rows and 129 eligible source roots.
Use `artifacts/c-t-response-bank/inputs.json` and `checked/report.json`.
Database SHA-256:
`a39577bccd84f20823889c09aab8f1eccb57af217a178ecd60627fedb9ffd20f`.

A fresh seven-case prefix search reproduces the **identical T certificate bytes**
in 28 discovery calls and repeats full actual-init/720-order/SQL/canonical
acceptance plus both full controls. Known partial positives and work/row UNKNOWN
controls pass. The six other cases remain UNKNOWN without reaching their caps;
the whole regression batch uses 54,427 calls. Earlier UNKNOWN attempts remain
unchanged; the later complete certificate settles only the finite first-T claim.

No complete seven-choice initial root is installed. The old 730-program boundary
checkpoint and selected policy remain unchanged. Next construct compatible
second-piece parents for the other initial pieces, reusing exact full-state
subgames where actual Game replay matches. A complete first-bag return into C
would still leave certification of a nonempty policy-closed subset and guaranteed
entry into it. Neither C membership nor this first-T response establishes safety
for subsequent bags.

[C-I-RESPONSES.md](C-I-RESPONSES.md) subsequently adds checked I-prefix
continuations and a 924-source / 8,941-fact bank. Its fresh regression retains
this identical T certificate; the other six initial cases and closure remain open.

## Limits and gates

At most four Game workers run total, including acceptance in the same worker
slots. Discovery keeps the sixteen-million-call/fifty-wall ceiling; C4 attempts
use one million calls and prefix attempts four million. Existing 32,768-entry
memo, 65,536 combined-positive-row and eight-MiB/no-mmap SQL limits remain.
Observed C4 query maximum RSS is 68.95–90.83 MiB for the first batch and
74.95–86.70 MiB for the J batch; the final full bank checker measures 140.94 MiB.
These data bounds/observations are not hard or aggregate process-memory proofs.

Game, public Bend laws/proofs, pins and native SQLite/vendor are unchanged.
The unchanged native adapter passes a fresh 168-fixture/568-C-query compatibility
recheck and its transaction/typed-value/error controls; see [SQLITE.md](SQLITE.md).
Ordinary 114-law/default and other native regressions are not repeated; kernel,
external/GPU/root workspace/merge and formal Rust/host/codec/backend/hard-memory
gates remain open or unrun. The full initial-entry and infinite-play goals remain
unachieved.

| Local stage | Audit SHA-256 | Manifest: files / bytes / SHA-256 |
|---|---|---|
| `c-t-second-frontier` | `70555521f0487f90aafe8c6a6bea5a95143ae5c92ab5795f7e7d7b8001a00985` | 3 / 142,795 / `d92c10c7f80120be3de9bf507e60a1595f56fd9e63c6ee7c1109feac7e04e157` |
| `c-t-second-suffixes` | `3f75973bad86460458b04c21865eeee99c223e9bc498163cdd9837de0c6dc6ea` | 297 / 857,273 / `4e8e0baf74c9bb4f02c1b163bba6a378e240584416eefb370ad62331448579b0` |
| `c-t-search-bank` | `4b1c9915fe761b8692e208dbbebc58aaa693628d4879e96fd813884544234bd9` | 9 / 2,027,903 / `de324753c1624ce70c6ba275deb9aad1933262504bcfd885261c18d287124a12` |
| `c-t-j-frontier` | `14a04c62e06191ef92dfe48227108f1fe6808e47d31680710713cc15ba82a24d` | 3 / 41,070 / `e335f653fa91edbbcfbdd8fdf97bfcfa03b55cb5aa2ce2f8ae4b05966df9b65e` |
| `c-t-j-suffixes` | `eb5d901217390a7d61f80156f3b2caaa5939702e8608904453e56425c8b16860` | 470 / 1,075,365 / `c8a6ce26598b5e12e2a888bc1b353d34ddeee8d06ef155f2fd47c75a7d8d8193` |
| `c-t-composition-bank` | `92fd08b237c2e3222074a6255f80e8581fb1d88e991885c3fe6d515766f28e47` | 9 / 2,042,642 / `2c980d34ef086de0c0713dafa16ffbd03a58475f7dba67702517d94169cac0fe` |
| `c-t-composition` | `48486d7247f80c39e900866a357ac434d098437ebe6dbf907e198be3d51de9e9` | 36 / 304,172 / `ff8feacfe83758d695ed1ca9ae619e85e76cfdbeb29a8d76c6848b1ce4f3e4ff` |
| `c-t-response-bank` | `217104ade7b7356075986bc577be3f18703ae797473602833205f053fb9b8a07` | 9 / 2,040,128 / `1e6cf9d959d66a722fc6597b7dec4311ab39f8cf6e04a132e3cfc93e83e1d436` |
| `c-t-response-regression` | `3caa1ef0cd4303bcc067b547a839571aa1971c07029e28076e6243fdf5378de1` | 79 / 183,849 / `660216217f973c9a5849bf56d4ad92986adbf08b6e1e596809a2f265bbc98d62` |
