# Current status

The scoped Bend renewal experiment completed its first metered overnight run
on 2026-11-25. The previous JavaScript/Python search pipeline, vendored SQLite
layer and ignored research artifacts were removed. Historical finite search
counts remain in Git history where tracked.

The forward bag-return experiment was stopped and its local run files and
benchmark artifacts were deleted. The historical measurements below record
what the trials observed.

The retained Bend library has ordinary proofs for geometry, hard-drop placement,
clearing, bag accounting, successful histories, and conditional online-policy
and return-certificate soundness. Two literal fixed-stream families and other
finite examples are still in `Examples/`. These claims are scoped to their
statements. The game kernel retains the 20×10, hard-drop-only variant.

**Infinite play remains open.** There is no certified nonempty policy-closed
family covering every legal next piece, and no guaranteed online entry from the
empty initial state. Independent kernel checking and a formal bridge to the
canonical Rust game are also open.

The per-entry Bend check budget is 20 CPU seconds and 60 wall seconds.
The existing rolling-to-canonical roof proof reached the former 10-second
CPU limit and passed with the new budget in 10.65 CPU seconds.

The CPU-only composed roof-leaf check reached its 135 CPU second
ceiling. It passed after the ceiling was doubled to 270 seconds,
using 139.4 CPU seconds, 154.95 wall seconds, and 2.73 GB peak RSS.
Routine and other extended check budgets are unchanged.

The [value laws](Proofs/ValueLaws.bend) give a threshold formulation of online
safety. They check the minimum over legal next draws, the maximum over one
placement after the current draw, threshold closure and finite-prefix safety
for a certified Atlas or exact turn support without stored placements, an
arithmetic form for binary indicators, and the
natural-rank bound on target-free transitions. Finding a compact score with
closure and entry from the actual empty board remains open.

The [linear policy](Tetris/Linear.bend) uses raw board bits, with one affine
form per action in each observed piece and bag context. Bend checks its
maximum score, tie rule, and conditional closure and empty-board entry
theorem. The local example distinguishes replaying the selected move from
finding some preserving move. The checker rejected scratch mutations of the
tie comparison and the selected-move check. A concrete linear candidate
that passes both closure and entry remains open.

Three [affine obstruction laws](Proofs/LinearLaws.bend) rule out opposing
action rankings on balanced board diagonals, including a rectangle formed
by swapping the first columns of any two boards. The zero-score policy
loses on a checked two-bag prefix from empty. A scratch mutation weakening
the strict inequality failed the proof check. A legal adversary certificate
covering all coefficient assignments remains open.

A [four-board T→O witness](Examples/LinearTail.bend) makes the affine
obstruction concrete in the Bend engine. Each original has one surviving
T placement over the two drops, and swapping the first columns forces the
opposite rotation on both swapped boards. One affine form per action
cannot cover all four turns. A scratch mutation skipping the forced O
reply failed the proof check. Their reachability or forcing from empty
still needs proof.

The [Markov laws](Proofs/MarkovLaws.bend) check exact-state transition
equality, history splicing, and deterministic positional play from an
existentially closed family. The mathematical projection from a winning
history-dependent strategy is documented in REFERENCE. A maximum over two
affine forms repairs the T→O witness while retaining fixed visible-turn
selection. The exact one-form embedding and the bank's Markov choice both
check. The proof suite rejected always choosing column zero and ignoring
later forms in the bank. Winning entry and closure remain open.

The [process laws](Proofs/ProcessLaws.bend) formalize the two-stage choice
relation, player/adversary duality, monotonicity, additive trace counts,
and exact bag balance. Combining the bag and board balances gives a
checked 35-placement divisibility law for every exact successful cycle.
The two residue equations give a state-dependent phase on paths from
init. These results apply independently of any proposed strategy. The
ordinary check rejected both a universal replacement for the adversary's
draw quantifier and counting refills at outgoing masks.

The [horizon choice laws](Proofs/ChoiceLaws.bend) check that finite survival
iterates the exact choice operator, that surviving regions are nested, and
that player and adversary tests are complementary at every depth. From
finite failure evidence for each reply to a legal draw, they construct
one horizon at which that draw defeats every reply. A checked shaft
example survives one turn and loses within two. The reference derives the
infinite-horizon fixed point and 35-turn phase reduction mathematically.
The ordinary checker rejected mutations that made draws existential or
used the minimum reply cutoff as the common bound.

The [board codec laws](Proofs/BoardCodecLaws.bend) and
[catalog laws](Proofs/CodecCatalogLaws.bend) check a rule-defined dense
bijection with exact subtree counts, full-key snapshot selection, and
typed rank/select round trips. A native Bend emitter materializes two
fixture tables as source literals. The emitted tables checked equal to
the reference builds. The materialized native query had no table builder
or catalog lookup. The checker rejected a branch-boundary mutation and
an ignored hole cap. These proofs describe the accepted board language.
Reachability, the full Rust rule set and exact ID correspondence are
separate obligations.

The [reachability probe](Examples/RunCodecReachability.bend) sampled
4,096 IDs uniformly with replacement from the 396,487,310-board 10×4
two-hole carrier. The scan found no parent at cap 4 for 25 distinct IDs.
All 25 had a parent at cap 20. The other 4,071 had a cap-4 parent. The
estimated share excluded by the cap-4 scan is 0.61%, or about 2.42 million
IDs, with a 95% Wilson sampling interval of about 1.64 to 3.57 million.
This estimates only the capped no-parent class. The run took 195 s
elapsed and peaked at 5.75 MiB process RSS. The final executable
replayed all 25 findings. A separate native control at ID 340211224
also has no cap-4 parent. The Bend proof checks an actual five-row
clearing predecessor for that control and rejects a mutation that
ignores clearing moves. The optional kernel check requires the
unavailable pinned Lean 4.34.0. The raw CSV is retained under
`artifacts/codec/reachability/`. The [scope and reproduction commands](REFERENCE.md#reachability-sampling)
cover the capped-history premise.

#### Reachability exclusion iterations

1. Establish a counterexample under the full 20-row game. The
   [control](Examples/CodecReachability.bend) has a solid column and a
   separated height-20 column with two holes. Bend checks acceptance by
   both the original structural predicate and the streaming rules. The
   wide executable round-trips ID 12700963026976256 for the 10×20
   two-hole key, and the complete native predecessor scan returns false
   at cap 20. The checked scan soundness law supplies the exclusion
   implication. This result identifies one concrete ID in the
   unrestricted history model. A compact proof and exact prefix count
   for the broader family are open.

2. Use the existing unique, in-bounds placements in the predecessor
   scan. The completeness proof maps any successful rotation to its
   equal-shape representative and reuses inverse shift and board
   coverage. Six interleaved runs per revision reduced median retired
   instructions by 37.2% for each exhaustive negative control at cap
   4 and cap 20. The early positive control differed by less than
   0.1%, and peak RSS was unchanged. A separate short-circuit prototype
   saved 1.5–2.0% instructions on the negative controls and was left out.
   The ordinary suite, native controls, and a deliberate missing-action
   mutation checked as expected.

3. Prove the hole-mask factor for an isolated pair of height-20
   columns. Choosing two holes with at least one of them in the three
   rows below the top gives 51 masks. The
   [pair-count law](Proofs/CodecCapGapLaws.bend) equates grouping pairs
   by upper-only and mixed choices with counting by the higher hole.
   There are 72 ordered nonadjacent column pairs and 3,672 candidate
   boards. The native scan ruled out all 122 distinct probes that varied
   each axis independently. The full cross-product scan is separate.
   The counting factor runs without a board table. All 31 ordinary
   checks passed, and the checker rejected dropping the upper-only
   pair term.

4. Prove the position factor for two labelled nonadjacent columns at
   any width. Shifting the right column by one reduces the separation
   and board-edge tests to the bounds of an ordinary pair. The
   compressed count agrees with counting both role orders for each
   possible rightmost column. Multiplying by the hole-mask factor
   checks the 3,672 candidate layouts algebraically. All 31 ordinary
   checks passed. Counting adjacent columns fails the position law.

5. Count the rest of a partially read gapped column from the
   unread upper and lower slots, remaining hole quota, and whether
   an upper gap has already been seen. The terminal and branch
   laws check every quota state. A hole in the upper group satisfies
   the required gap, and a hole in the lower group only spends
   quota. This gives the correction count at intermediate prefixes
   without listing hole masks. The focused checks passed, and the
   checker rejected counting lower holes as upper gaps. The suite
   hit the CPU limit in unchanged entries. Row-sweep checking also
   hit the limit in a separate baseline checkout, and the unrestricted
   row check passed when isolated. The independent kernel still
   requires Lean 4.34.0.

6. Count complete-column suffixes by the two roles still needed and
   whether the next column borders an already selected role. The
   checked terminal and empty, solid, and gapped branch equation
   applies to every state and every gapped-column multiplicity.
   This supplies the complete-column part of the prefix counter
   with no stored table. The focused check passed and retaining an
   adjacency restriction across an empty column failed the branch law.
   The suite hit the CPU limit in the unchanged unrestricted-row entry.

7. Connect the complete-column and hole counters by weighing each
   possible disposition of the open column by its continuation count.
   The laws check the first cell, subsequent upper and lower cells,
   and closing the column. A prefix of occupied cells still admits
   both a solid and a gapped column, so its count adds both alternatives.
   All 31 checks passed. Dropping the upper-gap flag fails the upper-cell law.

8. Add a bit cursor with a state between columns and a state inside
   an open column. The tests for starting, splitting, and closing
   now check the actual cursor transition rather than just the
   count factors it calls. Both child counts add up to the current
   count, and an exhausted cursor agrees with pattern membership.
   All 31 checks passed. Skipping the role update when a column closes
   fails the cursor proof.

9. Remove the whole audited family with
   [CodecCapGapWide](Tetris/CodecCapGapWide.bend). The exhaustive native
   predecessor scan completed for all 3,672 distinct layouts at cap 20.
   The checked completeness and history laws justify the exclusions.
   The new codec rejects all 3,672 candidates. Its 10×20 two-hole
   capacity is 13,122,489,671,314,174, down from 13,122,489,671,317,846.
   The native probe checks the dense endpoints and IDs near the old
   witness. Across six interleaved runs per variant of 16 round trips,
   median retired instructions differed by 0.14% and peak RSS was
   identical at 1,916,928 bytes. All 32 checks passed. The audit receipt is
   `artifacts/codec/exclusion-iterations/03/exhaustive.csv`.

10. Prove the [general count-subtraction law](Proofs/CodecDifferenceLaws.bend)
    for every prefix and arbitrary admission and exclusion predicates.
    The admitted count partitions into retained and removed completions.
    The removed count is the intersection with the admitted language.
    Subtracting it gives the exact retained child weight for dense
    ranking and selection. This law is stated for mathematical counts.
    All 33 checks passed. Counting excluded but inadmissible boards
    fails the partition proof.

11. Prove that a backward-closed pattern excluding the empty board
    stays impossible along every finite successful Bend history.
    The closure premise needs only live, normalized, packed parents
    with valid bags. This handles impossible boards that have local
    predecessors inside the same pattern. An independent reading of
    the statement confirmed its conditional scope. A witness for
    closure of a larger concrete family remains open. All 33 ordinary
    checks and the existing negative controls passed.

12. Share the inverse traversal between the ordinary and filtered
    predecessor scans. The new completeness law covers any predicate of
    the target and parent board, evaluated only after matching an exact
    replay. An independent reading confirmed the false-scan implication
    for qualifying parents. Native controls retained IDs 340211224 and
    12700963026976256 and checked a predicate that accepts the empty
    predecessor of an O drop. On the cap-four negative fixture, two
    interleaved runs per variant differed by 0.014% in mean retired
    instructions and reported 16 KiB more peak RSS with the filter-capable
    scanner. This change supplies a tool for checking concrete families.
    The closed-family count in the codec remains 3,672.

13. Prove that merging a piece onto a live board cannot complete any
    overflow row. A placement replaces at most four consecutive
    columns. One edge column therefore keeps its old zero overflow
    bits, which forces the corresponding bits of the full-row mask
    to zero. The proof shares the live-column flags with the existing
    height bounds. Independent statement review confirmed the pre-clear
    scope, and the checker rejected a mutation that selected the wrong
    edge.

14. Compute the four root weights directly with the existing exact
    height-count transition. The new [arithmetic law](Proofs/CodecArithmeticLaws.bend)
    equates this table-free result to the root of the checked suffix
    builder for arbitrary width and height bound. An independent native
    word enumerator agreed on all four states for height bounds 0–4
    and widths 0–6. The larger 10×20 pattern totals 7,883,601,840,072
    candidate boards across three highest-hole rows. Their backward
    closure remains open.

15. Connect the full-height escape scan to backward closure. If the
    scan finds no outside parent for each member, every qualifying
    legal draw and play ending in that family starts inside it. The
    proof retains equality between the drawn turn's board and the
    original parent state's board. Independent statement review
    confirmed the exact family-wide premise, which still needs a
    witness for any concrete family.

16. Prove the source-to-destination row index for stable filtering.
    When every marked removal lies below an in-range, unmarked row,
    that row moves down by the exact removal count. This covers
    nonconsecutive marks and symbolic word widths. The proof shares
    the subtraction lemma with the existing return-row proof. The
    independent statement review confirmed the mask premises. The
    link to the actual top row after a game clear is a separate step.

17. Reduce the escape obligation for any two-board family to one scan
    per named member. The checked [example](Examples/CodecReachability.bend)
    starts with the audited cap-gap board and adds an O drop at
    columns 4 and 5. Bend checks the exact replay and the empty seed.
    Both native escape scans return false and the ordinary scan finds
    a parent for the board with the O. The native scans supply the
    example's two premises separately from ordinary proof checking.

18. Connect stable filtering to the actual four-step clear. A merge
    from a live, normalized board followed by a positive clear moves
    the pre-clear row at index 19 plus the full-row count to row 19.
    The equality covers all ten columns. Independent statement review
    confirmed its source-row scope. Attributing those cells to the
    dropped piece and proving their horizontal shape remain open.

19. Prove that reading a shifted column at row `r` reads its
    original bit at row `r + shift`. The law covers all native
    column words and natural row and shift indices, including reads
    beyond the word. The proof shares the high-zero padding lemma
    with stable filtering. This supplies the bit correspondence
    needed to lift piece geometry through a hard-drop shift.

20. Check the horizontal rows of all canonical pieces and
    rotations. Each packed row at indices 28–31 contains at most one
    run of occupied cells, including the case of an empty row.
    The law reads the actual zero-shift sprite window. The arbitrary
    hard-drop shift and placement on the board are subsequent steps.

21. Attribute the entire overflow row of a merge to the dropped sprite.
    For any row at or above index 20, every live parent column contributes
    zero. The exact merge union then gives the ten sprite-row bits.
    This is a pre-clear identity with a live-board premise. Independent
    statement review confirmed its scope.

22. Factor whole-column candidate completions into remaining cap
    arrangements and a bounded ordinary-height count. The laws cover
    every role and adjacency state, including too few slots to place
    the required caps. The first column partitions into solid cap,
    gapped cap with its hole multiplicity, and ordinary height.
    The native option enumerator agreed on 1,260 small states and
    the 10×20 bucket totals. The bit-prefix cursor for this larger
    pattern and its backward closure remain open.

23. Identify row 19 after a positive clear with the exact dropped
    sprite at row `19 + k`, where `k` is the number of cleared rows.
    The law composes the source-index proof and overflow attribution
    on a live, normalized board. It covers all ten columns of the
    clear result. The bridge to the accepted draw-and-play outcome
    and its line count remains open.

24. Share the whole-column and ordinary-first height profiles. One
    structural role match now supplies the ordinary suffix width.
    The ordinary-first branch adds one height and resets adjacency.
    The exact product and first-column partition use the same
    proof specification, removing 46 lines across the three source
    files. The differential runner and the 10×20 bucket totals agree.

25. Lift the finite sprite catalog proof to every vertical shift and
    row. Each shifted lane reads the same original row index. That
    index either lies in the checked four-row catalog or outside the
    packed-cell band, where the row predicate accepts the empty
    support. The law covers arbitrary natural shifts and row indices.
    The four-lane observation still needs its board embedding.

26. Define row contiguity on lists and check its agreement with the
    four-lane sprite test. Adding empty cells on either end preserves
    the predicate exactly. Taking a prefix preserves an existing run
    bound. The implementation builds right padding in a single append.
    Independent statement review confirmed the truncation premise.
    These laws support the actual ten-column placement proof.

27. Count open ordinary columns whose consumed top bits are all zero.
    The remaining height cap can be smaller than the bucket bound.
    The full-cap weight recovers the ordinary-first branch. Lowering
    the cap by one partitions off exactly the newly fixed positive
    height and its parity-adjusted suffix. The native option oracle
    covers the partial-height cases as well as the earlier full
    buckets. The remaining cap-column cases still need a shared
    bit-prefix cursor.

28. Connect an accepted draw and play from a normalized parent to the
    engine's raw clear. The successor board equals the cleared merge
    of the original parent and selected piece. Its reported line
    count equals the population of the merged full-row mask. The
    proof transports the exact board and piece through the draw and
    reuses the placement-fit and clear-completion laws. Independent
    statement review confirmed the normalization and acceptance premises.

29. Apply sprite attribution to accepted moves with positive line
    counts. For a live, normalized parent, the successor's row 19
    equals the exact landed sprite's row at index 19 plus the
    reported line count. The proof uses the accepted board and
    count equalities once and lives with the reusable attribution
    proof. Independent review confirmed the positive-line premise.

30. Lift the four-lane row predicate through the actual ten-column
    window update. The proof describes each board observation as
    empty padding around the sprite followed by a ten-column prefix.
    It covers right-edge clipping and selectors beyond the board.
    Every canonical sprite placed after any vertical shift therefore
    has at most one occupied run in each row. Independent statement
    review confirmed the generic window premise and selector scope.

31. Use the existing arithmetic parity test for a fixed positive
    column height. The checked parity law supplies the same
    parity-adjusted suffix weight as the reference recursion.
    A matched 10-million-call native benchmark cycled heights
    1–18, with four ordinary suffix columns and one cap choice.
    Two interleaved runs per variant produced identical checksums,
    with 28.3% fewer retired instructions for arithmetic parity
    and similar peak RSS. The full native counting oracle passed.

32. Expose the exact accepted zero-clear transition. Its merged
    full-row mask is zero, and the successor equals that merge.
    The union law expresses the same board as the parent OR the
    exact landed sprite. The proof reuses the accepted line count,
    the zero-count mask law and the exact merge identity.
    Independent review confirmed the normalized parent and exact
    zero-line outcome premises.

33. Compose accepted positive-clear attribution with the reusable
    canonical sprite row law. A successful positive clear produces a
    contiguous row 19. Equivalently, a gap between occupied cells in
    that row forces zero cleared lines. Independent review confirmed
    the live normalized parent and exact accepted replay premises.

34. Count the lower suffix for a candidate cap whose highest hole
    is fixed. The checked formula gives one completion when the
    second hole is already fixed and one per unread row otherwise.
    The zero and one next-bit branches partition the remaining count.
    The native oracle enumerates all splits of a six-bit lower word,
    including prefixes with too many holes. All candidate bucket
    totals are unchanged.

35. Prove that two occupied cells separated by at least one zero
    break horizontal contiguity. The reusable list lemma allows
    arbitrary trailing bits. Its public transition law applies to
    exactly two cells with zero margins beside them. When row 19 of
    an exact accepted successor has this pattern, the drop cleared
    zero lines. Independent review confirmed the exact row shape
    and accepted replay premises.

36. Prove backwards preservation of solidity at a single column.
    A solid column of an accepted zero-clear successor also has a
    solid parent column at that index. The indexed proof combines
    the exact successor union and the actual landing order for a
    live normalized parent. This handles ordinary columns even when
    some other column has a gap. Independent review confirmed the
    indexed scope and zero-clear premises.

37. Check canonical packed sprite column geometry. The occupied
    lanes are consecutive, adjacent occupied lanes share a row,
    and the sole single-lane orientations are vertical I. The
    proof uses the actual shape constructors and zero-shift window.
    Transport to the landed window and accepted board remains open.

38. Check the weighted bit prefix of a fixed-highest-hole cap.
    Rows above the chosen hole are forced filled. The chosen bit
    distinguishes the solid and gapped roles. The solid suffix is
    forced filled, while the gapped suffix counts exactly one lower
    zero. One split law covers the readable states. Native controls
    exercise both positive and zero continuation weights. The role
    weights are inputs to this stage.

39. Recover the exact two-cell gap from a column decomposition.
    Two columns have a set top cell at row 19 and at least one
    ordinary column separates them. Every ordinary column has
    height at most 19. The law gives the exact observation needed
    by the accepted zero-clear theorem. It shares row observation
    and column height proofs and leaves full family closure open.

40. Check the first-bit partition of a candidate column. Zero
    selects the ordinary-height prefix. One selects the weighted
    pair of cap roles, with each role's continuation calculated
    by the exact whole-column count. The proof preserves role
    adjacency, ordinary parity and the empty-column requirement.
    Native tests recompute the split for all three 10×20 buckets.

41. Check scalar vertical support for packed sprite lanes. A
    nonzero lane with the exact encoded bottom and a shift within
    its drop distance observes zero below the old column height.
    The zero lane is empty under any shift. Shared natural-number
    addition bounds replace duplicate proof bodies while the old
    helper names still resolve for existing callers. Lifting the
    scalar result to an indexed actual drop remains open.

42. Carry the scalar support bound through the actual hard drop.
    The canonical shape catalog supplies exact lane encoding, and
    the common minimum shift satisfies each lane's drop-distance
    bound. Window insertion transfers that fact to physical columns,
    including clipped empty lanes at the right wall. The public
    indexed law covers every live parent and proves that its landed
    sprite has no cell below the old height in the same column.
    The focused proof and all 35 ordinary entries passed, and both
    negative controls were rejected.

43. Prove that a successful zero-clear drop preserves the entire
    mask of every parent column already occupied at row 19. The
    landing proof forbids new cells below row 20 in such a column.
    Acceptance bounds the successor height by 20. A nonzero
    contribution would have a first occupied cell, contradicting
    one of those two bounds. This transfers the exact mask and
    all its holes once the parent top cell is established.
    The ordinary suite passed all 35 entries and rejected both
    negative controls.

44. Rule out an isolated landed ceiling cell above a hole at
    row 16, 17 or 18. The obstruction tests a single sprite column
    and its neighbors. Only shifts 9–12 can put a packed bit on
    row 19. Those four shifts reduce against all canonical piece
    orientations, and the row-index law handles all other shifts.
    The same neighbor scan works on the placed board because
    all clipped lanes at a fitting right-edge placement are zero.
    All 35 ordinary entries and both negative controls passed.
    A focused control detects a three-cell strip at the right
    edge and rejects that same condition for a four-cell I column.

45. Preserve the isolated gapped cap through an actual successful
    zero-clear drop. Accepted replay supplies horizontal fit and
    the live successor ceiling. The successor gap and neighbor
    bounds transfer to the sprite through the exact union. The
    checked obstruction denies the sprite the top cell, and the
    ceiling-column law proves equality of the whole cap mask.
    The same obstruction accepts a separately proved sprite gap
    for the later solid-cap case.
    All 35 ordinary entries passed and both negative controls
    were rejected.

46. Prove that a packed board with an occupied upper row must
    occupy every lower row. If every other column is absent on a
    selected lower row, the exact row union forces that cell in
    the selected column. A companion fold proof obtains the
    occupied upper row from any known column bit. This is the
    support argument for the solid cap once the ordinary
    parent columns and gapped cap are known to miss its row.
    The accepted zero-clear law now composes that argument
    with landing support and preserves the solid cap's full mask
    under those exact parent row premises.
    Reusing the existing bit proof kept the paired check within
    its CPU limit. All 35 ordinary entries and both negative
    controls passed.

47. Close the two-cap reachability proof for the full 20-row
    hard-drop game. Indexed column coverage forces zero clears,
    and the exact union carries every ordinary height bound back
    to the parent. The gapped cap survives first. Packed
    predecessor coverage then forces the other cap to supply the
    gapped cap's hole row, and its whole mask survives too.
    The same history induction handles a family parameter fixed
    at runtime as well as a closed predicate. Empty is outside
    every two-cap layout, so all successful histories avoid it.
    The exact counted pattern is a subfamily, including the
    two existing positive replay controls. The executable
    prefix language still needs to be connected to this predicate.
    All 35 ordinary checks and both negative controls passed.
    The focused reachability entry checks both cap orientations.

48. Implement a top-down, column-major exclusion cursor for a
    fixed highest-hole bucket. The native Bend oracle independently
    tests complete masks and agrees on the count and acceptance at
    every prefix of both 4×4 buckets, with 6 and 36 matching boards.
    Full-height controls exercise every split along five paths,
    including both cap orientations, all three highest-hole rows,
    and two wrong-bucket rejections. The executable cursor still
    needs the universal partition and board-predicate proofs. All
    36 ordinary entries and both negative controls passed.

49. Prove the local count equations for the fixed-bucket cursor.
    An exhausted boundary or rejected prefix counts its acceptance
    bit exactly. A fresh column, an undecided or fixed ordinary
    suffix, and every readable cap suffix each split into the sum
    of their two bit continuations. The ordinary proof handles
    both clipping above the height limit and closing an empty
    column. The cap proof includes closure into the next column.
    The next theorem must link the cursor's remaining cell count
    to those equations to obtain exact masses at every depth.

50. Prove exact accepted-suffix counts at every prefix from the
    initialized fixed-bucket cursor. The unread-cell invariant is
    preserved by each transition, including rejecting transitions
    and cap normalization. Induction gives equality with the full
    binary decision tree that scans and tests each completion.
    The statement covers arbitrary prefix lengths and valid
    dimensions. The next bridge is between terminal acceptance and
    the independently stated unreachable board predicate. All 38
    ordinary entries passed and both negative controls were rejected.

51. Run the larger two-cap exclusion in an opt-in native format.
    The two formats share the dense rank and select implementation.
    The new format passed the sampled boundary and nearby-ID
    round trips, rejected both the original excluded board and
    its O-lift, and observed exactly the predicted capacity drop.
    The original entry points retain the audited 3,672-layout
    ID format. The generic subtraction code has native evidence.
    Its full proof still depends on the bucket-disjointness and
    structural-language bridges. All 39 ordinary entries and both
    negative controls passed, along with both native formats and
    the reduced-board prefix checks.

52. Extend the backward-closure exclusion to two caps with one
    hole each. The higher hole fixes the first role and the lower
    hole moves to the other cap. A checked history law rules out
    all such boards from empty. Both orientations pass the
    board-predicate and structural controls, and the controls
    reject a reversed role and the old solid-cap witness.
    For a fixed highest hole, the same counts of separated
    labelled positions, lower-hole choices and ordinary height
    words give the same candidate total as the original family.
    The combined projection is 0.120154% of the raw 10×20 two-hole
    key, still 54 fixed-width bits. The later prefix-count pass checks
    the split-hole cursor; codec integration remains open. All 39 ordinary entries
    and both negative controls passed.

53. Test the denser part of the ID space near the O-lift witness.
    An independent native mask audit agreed on all twelve
    structural IDs immediately above the witness. Eleven matched
    the exclusion and one remained. The benchmark starts its
    second workload at that retained board and takes twelve
    consecutive family IDs, prepared outside the timed interval.
    Both formats round-trip the same input boards.

    In the second workload, paired structural encode and decode
    batches took 195 and 554–556 ms. Family batches took 195–196
    and 553–557 ms. All four processes peaked at 2,129,920 bytes
    RSS. Plans built in 2–3 ms. The spaced rerun also showed
    comparable timings, at 203 ms to encode and 798–803 ms to
    decode each batch. These are 12-board pilot workloads.

54. Verify how the fixed-bucket cursor reads an entire column.
    The independent word predicate gives an ordinary height by
    checking for one bottom run of filled cells, or classifies a
    solid or two-hole cap by its upper rows, designated hole cell
    and lower zero count. Bend checks exact agreement with the
    cursor's next column boundary or rejection, for all word
    widths and suffix states in scope. This establishes the
    column step needed to compare whole-board acceptance.

55. Verify the whole-board grammar and disjoint highest-hole
    buckets. The grammar consumes complete 20-cell columns and
    agrees with the runtime bit cursor for all three buckets and
    every word of the given width. To accept, the lower bucket
    must read a gapped cap. That same column fails the higher
    bucket: its designated hole cell is filled and its lower
    suffix contains the lower bucket's hole. The proof also
    covers rejection before either cap is reached. The board-mask
    correspondence and combined codec proof remain open.

56. Verify the combined count used by the native three-bucket
    cursor. Reading any prefix preserves disjointness between
    each pair of buckets. At the end of a word the sum of
    acceptance bits equals acceptance by their union. Induction
    on the remaining cells then proves the exact union mass at
    every prefix of the 200-bit layout, including the root and
    rejecting branches. The theorem calls the production
    `family_start`, `family_step` and `family_mass` functions.

57. Connect the gapped-cap classification to exact physical
    mask coordinates. The catalog mask proof checks low-first
    list interpretation, truncation and zero padding. The
    column-boundary laws show how top-down word chunks become
    right-to-left catalog masks. A gapped classification yields
    a constructive word with a filled upper part, the designated
    zero and exactly one lower zero. Bend checks that its decoded
    mask occupies row 19 and leaves row 16, 17 or 18 empty as
    appropriate. The disjointness proof now reuses that same
    word witness. Solid-cap and ordinary-mask facts, the placement
    of the two caps in the physical board, and the structural
    carrier proof remain open. A scratch mutation that interpreted
    the designated zero as a solid-cap decision failed the
    fixed-hole partition law. The native 4×4 differential and
    both 10×20 codec controls passed.

58. Verify the physical mask of each ordinary column and solid
    cap. Removing empty top cells preserves the decoded mask.
    An all-filled word decodes to the exact low-bit mask. The
    ordinary classifier therefore fixes both the length of the
    bottom run and its bucket height bound, and a solid cap
    decodes to the full 20-row mask. These are universal
    column facts for the three buckets.

59. Transfer the full-height reachability proof to the production
    filter. The typed column split preserves the whole-board
    parser. Its accepting role sequence yields the actual cap
    positions, their separation, and the height bound on
    every ordinary column of the decoded ten-column board.
    The same witness supplies both ceiling cells and the
    selected gap. The combined cursor's acceptance therefore
    contradicts every successful game history from empty with
    the decoded board as its endpoint. The proof allows all
    20 rows throughout that history.

60. Verify exact column populations and align the physical board
    with the structural catalog. Each ordinary height is both the
    physical height and number of occupied cells. The solid cap
    has height and population 20, and the gapped cap has height
    20 and population 18. The production catalog's right-to-left
    list contains exactly the masks of the physical decoder.
    These results supply the carrier proof's geometry and
    arithmetic inputs.

61. Verify structural inclusion for the production two-cap filter.
    The accepting parser's running statistics establish an
    empty common mask, a completely occupied row union through
    row 19, an even number of cells and exactly two holes.
    The proof applies to all 200-bit words and every applicable
    hole cap. This supplies the subset premise needed to
    subtract the exact exclusion mass from the base codec.

62. Subtract the actual exclusion mass from the structural
    reference mass at every 200-bit prefix. The subset law
    gives the partition at complete words, and induction
    combines the two branches at each earlier prefix.
    The resulting retained reference tree has a checked
    dense rank and select, with inverse laws for every word
    and in-range ID. The production wide row-sweep counts
    and query loops still need their reference equivalence.

63. Apply the same history proof to the one-hole cap family.
    Its gapped cap has 19 cells, so the ordinary heights have
    odd total to make the complete board even. The one-hole
    predicate has a checked full-height history exclusion and
    shape and parity controls. The native count probe combines
    the same 72 labelled placements with the odd ordinary
    height counts and one designated hole per bucket.
    It reports 456,789,446,784 candidate layouts out of
    285,434,877,052,351 structural IDs, or 0.160033%.
    The projected 284,978,087,605,567 IDs still require 49 bits.
    Removing 3,959,900,341,695 IDs, about 1.387322%, would fit
    the key in 48 bits. This is a capacity projection. The
    one-hole predicate has yet to be implemented as a prefix
    filter.

64. Verify the native exclusion walk against the counted exclusion
    tree at every valid prefix. With zero excluded completions the
    walk returns a zero offset. At a leaf it rejects exactly the
    accepted exclusion word. On a filled bit it adds the exact zero
    branch count and derives the one branch count by subtraction.
    This checks the encoder's exclusion offset. Structural rank,
    digit subtraction, and the native decode path need their own
    equivalence proofs.

65. Verify encoder rank correction over natural numbers at every
    valid prefix and hole cap of at least two. For a retained word,
    its structural rank is the sum of its exclusion offset and
    retained rank. A word excluded by the family or absent from the
    structural reference receives no ID. The correction uses the
    production exclusion walk. Its base rank and subtraction are
    exact reference operations.

66. Verify native multi-digit subtraction at every positive radix.
    Given canonical operands whose values cover a zero or one incoming
    borrow, the result has the exact natural-number difference and
    remains canonical within the same digit limit. The production
    wrapper uses this routine at radix `2^37`. Paired 36-board runs
    before and after the change showed similar query timings and
    peak RSS for both workloads. The next correspondence step must
    connect each query's concrete operands to the checked bounds.

67. Check the scalar subtraction helper used by the filtered query.
    For counts below the square of the radix, the lift has at most
    two canonical digits. For a canonical ID that covers the count,
    the helper returns the exact difference in canonical form. The
    zero-count fast path is included. In paired 36-board runs,
    mean query times differed by at most 4 ms and peak RSS rose by
    16 KiB. The query still needs to prove the width and ordering
    premises for each concrete subtraction.

68. Verify the wide decoder's branch choice against the scalar
    interval split. Canonical inputs compare by exact value. The
    zero branch gets the original index, and the one branch gets
    the exact canonical difference. With child query agreement,
    the native branch returns the same word as the reference.
    Paired 36-board runs had the same peak RSS and mean query times
    within 5 ms. The whole walk still needs exact valid counts and
    correspondence for the leaves and shortcut paths.

69. Check the complete structural decoder walk against table select
    for any canonical ID. The premise pairs each reachable row-sweep
    prefix with its exact canonical count and each leaf with the
    reference acceptance test. The proof checks branch offsets, the
    zero test at accepted leaves, and rejection of nonzero leaf IDs.
    The production decoder specializes this walk to the native mass
    function at radix `2^37`. Paired 36-board runs had mean query
    times within 7 ms and used 16 KiB less peak RSS after the change.
    The premise still needs to be established for that function and
    the structural catalog.

70. Check the complete filtered two-cap decoder walk against retained
    table selection. The proof covers the zero-exclusion shortcut,
    rejection at excluded leaves, the exact left retained count and
    the right exclusion count computed by subtraction. The root
    exclusion count need only fit in two digits. The proof propagates
    that bound to all descendants and derives each subtraction's
    ordering premise from the checked subset partition. Exact
    canonical structural counts and catalog leaf agreement remain
    premises, as does the two-digit bound at the starting prefix.
    In paired 36-board runs, mean query times differed by at most
    6 ms and peak RSS was identical. Whole-process retired
    instructions increased by 0.33% in both workloads.

71. Discharge the two-digit bound for the actual production root.
    Each bucket has at most 72 ordered cap placements, 18 lower-hole
    choices and at most 20 heights for each of eight ordinary columns.
    The three buckets together are bounded by `3888 * 20^8`.
    A symbolic product comparison places this strictly below the
    square of the native radix. The checked bound is indexed by the
    executable starting cursor and both native radix factors. The
    filtered selection proof carries this bound to each descendant.
    In paired 36-board runs, mean query times differed by at most
    3 ms and peak RSS rose by 16 KiB after naming the radix product.

72. Reduce the structural decoder premises to numeric count
    obligations against the residual automaton. Its reference tree
    already uses the native cursor's transitions and acceptance
    rule. An induction also handles rejected subtrees. It converts
    exact canonical suffix masses into the complete decoder
    correspondence premise. The optimized row count and equality
    between the residual and catalog languages remain open.

73. Verify actual native counts at rejected prefixes and short
    suffixes. Rejected prefixes return zero directly, including
    every descendant. With at most four unread bits, the native
    codec uses the residual recurrence directly. The checked
    `2^n` bound ensures its result fits one canonical digit.
    Longer live prefixes still use the row-sweep transfer. In paired
    36-board runs, mean query times differed by at most 4 ms and
    mean retired instructions by under 0.003%. Spaced-workload peak
    RSS increased by 16 KiB and nearby-workload peak RSS held steady.

74. Verify that changing numeric representation preserves the
    unrestricted row transfer. A value-preserving lift, addition
    and scale commute with the actual residue convolution, the
    leading-empty state, the whole row scan and the final lane read.
    The proof specializes to the codec's wide arithmetic at arbitrary
    split radix factors. The direct closed native instance reaches
    the checker's normalization limit. This compares numeric
    backends. Residual-language count correspondence remains open.

75. Implement the split-hole prefix cursor by swapping the cap-role
    bit at the highest-hole row and reusing every other transition
    and count. Bend checks that the swap only permutes the two
    children and that every initialized split prefix has its exact
    continuation count. An independent mask oracle matches all
    prefixes in the two 4×4 buckets. Full-height controls check both
    cap orientations and rejection of the original family witness.
    The two families project to 15,767,203,680,144 exclusions and
    13,106,722,467,637,702 retained IDs on the 10×20 two-hole key.
    That is 0.120154% fewer IDs, with 54 fixed-width bits. A checked
    physical-language bridge and dense codec integration remain open.
    All 59 ordinary entries and both negative controls passed. The
    focused checker also rejected a role step that duplicated one
    child instead of swapping the two.

76. Check the split-hole cursor against its complete-column grammar.
    Both forms of the cursor reuse the same reader proof. On the
    original decoded board, the role swap identifies the cap with
    the designated hole and preserves the other ceiling cell and
    the ordinary height bound. The full-height history law now
    excludes every layout accepted by a split bucket. Structural
    inclusion, pairwise disjointness and mixed-family IDs are open.
    All 60 ordinary entries, both negative controls and the native
    prefix oracle passed. Moving the flip one row up broke the
    checked column proof. The targeted independent verdict reached
    the 10 CPU second limit.

77. Prove the three original and three split buckets are pairwise
    disjoint at every valid prefix. A split bucket rejects the
    original family's full cap. A cap with a hole in the higher
    split bucket's designated row is invalid in the lower bucket.
    This prevents double counting when adding the six exact
    masses. Structural inclusion and mixed-family queries remain
    open. All 61 ordinary entries and both negative controls
    passed. The focused check rejected removing the requirement
    that the two split buckets have distinct ordered hole rows.

78. Measure a candidate with the second hole in an ordinary column.
    The two-cap predecessor proof only needs an ordinary height
    bound. The native projection counts 25,222,165,068,672
    candidate layouts with two holes distributed this way.
    An independent native parity convolution agreed in all
    three buckets. The three families project to 40,989,368,748,816
    exclusions, or 0.312360% of the 10×20 two-hole key, with
    54 fixed-width bits. This key would need to lose 31.360592%
    of its structural IDs to fit into 53 bits. The ordinary-defect
    prefix counter and its catalog correspondence are open.
    All 61 ordinary entries and both negative controls passed.

79. Prove split-hole structural inclusion for the actual 10×20
    catalog and every hole budget of two or more. Each cap is
    20 rows high with 19 cells. Their required occupied rows
    complement each other, and their two odd populations cancel
    in the board parity. The column fold tracks row coverage,
    parity, two holes and the required empty ordinary column.
    It reuses the original catalog acceptance proof. The same
    cap shape witness also serves the disjointness proof. All 63
    ordinary entries and both negative controls passed. Changing
    the inclusion statement to allow only one hole was rejected.

80. Add the opt-in native mixed format for original and split-hole
    exclusions. The mixed cursor sums all six buckets and uses the
    same rank offset and select walker. Bend checks exact distinct
    prefix counts, the structural subset, full-height unreachability,
    reference subtraction and inverse reference rank/select. The
    state-machine partition proof is reusable across filters.
    Native controls cover both split orientations, capacity,
    out-of-range rejection, and round trips at endpoints and near
    excluded layouts. Mixed capacity is 13,106,722,467,637,702
    instead of 13,122,489,671,317,846 for the two-hole key. That
    removes 15,767,203,680,144 IDs (0.120154%) with 54 fixed-width
    bits in both formats. A native capacity sweep at every hole
    budget from 2 through 16 found no bit-width reduction. Native
    endpoint and split rejection controls also passed at budgets
    3, 4, and 8. The mixed exclusion count fits in two radix digits.

    `make codec-cap-mixed-bench` compares the same 36 boards per
    run in A/B/B/A order, on spaced IDs and a window near a split
    exclusion. All eight processes round-tripped every board.
    Build was 3–4 ms after the first structural run (15 ms).
    Process RSS rose by 32 KiB for the spaced inputs and 16 KiB
    for the nearby inputs. Peak memory footprint was 1,556,864
    bytes in each run. Input generation is outside query timing.

    | Workload | Structural encode / decode | Mixed encode / decode |
    | --- | ---: | ---: |
    | Spaced | 1,065–1,066 / 3,978–4,001 ms | 1,065–1,068 / 3,976–3,981 ms |
    | Near split exclusion | 704–705 / 1,775–1,781 ms | 708 / 1,776 ms |

    The observed timing differences were below 1% on these inputs.
    All 67 ordinary entries and both negative controls passed.
    The focused checker rejected replacing one split transition
    with the original transition. The targeted independent verdict
    hit the 10 CPU second limit. Full native-to-reference query
    equivalence remains open, including the base row-sweep count
    correspondence.

81. Verify the native mixed skip walk and natural-number rank
    correction for every valid prefix. The walk's zero-mass
    exit returns a zero offset. A positive branch uses the
    exact zero-child mass and derives the remaining mass by
    subtraction. One generic proof serves the original and
    mixed counters, and rank correction uses the same
    arithmetic in both formats. All 69 ordinary checks and
    both negative controls passed. A mutant returning a nonzero
    skip on the zero-mass exit was rejected. The independent
    BendTT check cannot model the dependent template callbacks
    in this proof. The base row-sweep rank and full native
    digit and decode equivalence remain open.

82. Verify the mixed native selection loop given exact canonical
    structural counts and matching leaf tests, a canonical index
    and a two-digit starting removal count. The proof covers the
    zero-exclusion shortcut and both branch routes, including
    computing the right removal count by subtraction. The original
    format now specializes the same proof. The native codec is
    unchanged. All 71 ordinary checks and both negative
    controls passed. A mutant passing the parent removal
    count unchanged to the right child was rejected. The
    structural row-sweep premises and public ID guard
    remain to be verified.

83. Check the native structural rank against its table using the
    decoder's exact-weight and matching-leaf premise. The rank
    walker now takes a symbolic radix and weight function, with
    the production entry supplying the same radix and row sweep.
    The proof establishes the returned rank's value and verifies
    digit validity with at most one additional digit per bit.
    The public digit allowance and base weight premises still
    need proofs. All 72 ordinary entries, both negative controls
    and the native cap capacity checks passed. The focused checker
    rejected using the one-child weight as the rank offset.
    Independent verdict was blocked by the missing Lean 4.34.0
    toolchain.

    An A/B/B/A pilot used the prior mixed binary and the rank
    refactor on the same 36 boards per run. Spaced encode times
    were 1,065–1,067 ms before and 1,068–1,071 ms after. Near the
    split exclusion they were 704–705 ms and 706–708 ms. Every
    run round-tripped all boards. Decode differences were below
    1% and peak RSS was 16 KiB lower in the new binary on both
    workloads. Warm build times were 3–4 ms, with one 18 ms
    first run of the new binary.

    A separate native projection broadened the same two-cap
    geometry at the two-hole budget to include one-hole words
    and bottom holes that allow all ordinary columns to have
    positive height. Projected mass was 44,118,897,058,944
    (0.336208% of the structural key), far below the 31.36%
    required to drop one bit. This combinatorial estimate has
    no prefix-cursor or catalog proof.

84. Check how much of the board can matter to its last drop.
    Every touched successor column is bounded by the corresponding
    landed lane's height, including placements that clear lines.
    When the ceiling has separated occupied runs the height is
    exact, since a last move into that shape cannot clear.

    A native capacity survey over 323 small-hole keys and 100
    additional full-height keys identified a 20-row, 85-hole key
    requiring just 0.508081% of IDs removed to go from 198 bits to
    197. For 90 holes the threshold is 1.727564% for 199 to 198
    bits. A seeded native pilot drew 1,024 full-height bit layouts
    per key. At 85 holes, 15 of the 117 admitted layouts had no
    full-height predecessor. At 90 holes the result was 22 of 274.

    In the subgroup with all columns at height at least 16,
    keeping only the top nine rows and replacing the bottom
    changed 0 of 73 and 0 of 199 scan results respectively.
    Those subgroups contained 5 and 13 layouts with no parent.
    With a stricter seven-row roof the counts dropped to 0 of
    20 and 1 of 52. The nine-row survey ran in 47.54 s wall,
    47.10 s user and 2.06 MiB peak RSS. These are sample results,
    with no exact mass estimate or bit-width reduction claimed.
    The checked roof height is a necessary condition for a drop.
    Prove that the scan result is independent of the lower
    completion before treating sampled roof classes as exclusions.

    Every sampled no-parent board had a gap separating occupied
    runs in row 19. A prototype that infers one shift per placement
    and replays the restored parent matched the full scanner on
    all 365 sampled boards with this ceiling. Routing the same
    draws through this shortcut used 0.95 s user CPU against
    29.15 s for the full scan. A smaller local test checks sprite
    fit and hard-drop contact inside the touched columns. It ruled
    out 12 of the 117 admitted layouts at 85 holes and 21 of 274
    at 90 holes, with no conflicts with replay. Fit alone found
    six exclusions in each key. Neither prototype supplies
    an exact prefix count or a proved codec exclusion. The local
    fit-and-contact rule is the stronger candidate for a compact
    column automaton.

    All 74 ordinary checks and both standard negative controls
    passed. The focused checker rejected changing the successor
    height law to require an untouched lane. The native survey
    and all three reachability controls passed. The independent
    verdict requires the unavailable Lean 4.34.0 toolchain.

85. Verify the executable gapped-ceiling filter. Its first-lane
    height fixes the shift for each piece, distinct rotation, and
    fitting origin. Actual placement proves the local top fit and
    recovers its parent window by erasing the disjoint sprite.
    Replaying the landing shift in that window proves contact.
    Together with the ceiling gap's zero-clear law, Bend checks
    that every legal arrival passes and every history from empty
    avoids the exclusion. The proof reuses the actual game shape
    catalog, including rotation deduplication and right-wall
    clipping.

    On the original native survey, the checked filter excluded
    12 of 117 admitted layouts at 85 holes and 21 of 274 at 90,
    with zero conflicts against the full-height replay scan.
    A separate native pilot over two 65,536-draw streams found
    908 of 16,303 and 2,170 of 33,108 respectively (5.57% and
    6.55%). These are estimates for the filter, with exact
    compatible-prefix mass and the dense codec still open.

    A separate check of 266,750 admitted layouts compared the
    raw predicate with one keeping only each column's top run,
    capped at four or five cells. Four cells changed 5,508
    results. Five changed zero. A literal Bend witness verifies
    the four-cell mismatch on the full-height two-cap fixture.
    Its left cap's fifth cell supports a vertical I in the local
    test, while its isolated right ceiling cell prevents a
    clearing arrival. This supports using five cells in the
    counted alphabet. Universal agreement still needs a proof.

    All 75 ordinary checks, both standard negative controls, and
    the native roof and reachability probes passed. A contact-reversal
    mutant failed the focused proof. The independent verdict
    reached the 10 CPU second limit.

86. Count structural completions conditional on one complete
    column profile word. Compile each profile into forced bits,
    intersect it with any fixed cells, and multiply row
    polynomials indexed by occupied-cell population. Bend checks
    the row gate and Pascal coefficients, the catalog identity
    equating holes to summed column heights minus population, and
    the final hole and residue test. A 4×4 full enumeration
    independently agrees for the unconstrained profile, both
    assignments to a free cell, a tighter budget and a conflicting
    fixed cell. A 10×20 fixture has exact mass
    17,794,567,279,877,322,299,131,873,025,842,561,024 by a
    separate parity calculation. Its two fixed-bit children each
    have half that mass.

    With an 85-hole cap the same profile has mass
    17,794,407,741,831,208,510,464,983,205,089,632,274.
    Independent polynomial coefficients agree. The 16
    assignments of four free cells partitioned this mass.
    Across 1,024 count calls, the native pilot used 0.62 s
    CPU and 1.52 MiB peak RSS. A mutant allowing full rows
    failed the checked row-gate law.

    Prove that changing cells below a retained slice preserves
    sprite fit when the sprite is contained in the slice, and
    preserves contact height comparisons strictly above that slice
    after erasure. This supplies the per-column proof needed by
    the five-cell alphabet. Attaching its bounds to every canonical
    lane and covering whole search windows remain open. A count
    conditional on one profile gives no total exclusion mass. The
    array correspondence and sum over all excluded profiles still
    need proofs.

    A native pilot computed fit from the height and capped run
    and contact from the floor or one extra occupied cell in the
    run. It agreed with the current executable filter on all
    266,750 admitted layouts. All 78 ordinary checks, both
    negative controls, and the native count probe passed.
    The independent verdict for the upper-slice proof could not
    start without Lean 4.34.0.

87. Prove that on any playable-height board, the executable
    gapped-ceiling exclusion depends only on the height and upper
    five bits of each column. A landed lane is contained in this
    slice, and its contact threshold is strictly above any
    nonzero slice cut. The proof preserves lane fit, comparisons
    against the inferred landing shift, the canonical four-lane
    minimum, placement enumeration and the ceiling-gap check.

    A native pilot pinned one excluded 10×20 board's five-bit
    slices and obtained 113,049,796,047,276,049,766,794,917,694,637,393,343,252
    completions at an 85-hole cap. This is one profile class from
    the native counter. An independent row-pattern enumeration
    agreed. For the same board, pinning only each capped run and
    its first gap gave a class over 54 million times as large.
    That larger class still needs a transfer proof. Exact aggregation
    over all excluded classes and array correspondence remain open.
    All 79 ordinary checks and both standard negative controls passed.
    The focused check also rejected a scratch mutation changing the
    cut from five cells to four. The optional independent verdict
    reached the 10 CPU second limit.

88. Verify that the first gap below a column's top run is enough to
    decide an active aligned lane. The canonical catalog's packed
    lane intervals are contiguous and have no occupied cells below
    their declared bottoms. After a valid shift, a gap in the landed
    interval rejects the actual lane fit. Below the interval, the
    shared retained slice gives the same fit and landing-distance
    comparison after erasure. This reuses the distance proof with a
    variable cut. The next obligation is to derive the slice and gap
    from the executable profile reader and lift this lane result to
    the full board predicate.

    All 80 ordinary checks and both standard negative controls passed.
    A scratch proof of contiguity for a fabricated lane missing its
    interior row was rejected. The optional independent verdict
    requires Lean 4.34.0, which was unavailable for this check.

    A native pilot bucketed 524,288 seeded draws by their minimum
    column height at the 10×20, 85-hole key. Of 65,739 admitted
    samples, 3,573 were excluded. Restricting exclusions to board
    minimum column heights of 19, 18 and 17 retained 9, 225 and 873
    exclusions, respectively (0.0137%, 0.3423% and 1.3280% of
    all admitted samples). The existing estimate-to-bit threshold
    is 0.508081%. For the height-17 subset the five-cell board
    law bounds the exclusion decision to the upper eight rows. The
    lower twelve rows have identical structural row factors across
    profiles for a given prefix, so an exact upper-band count can
    reuse their contribution. The pilot provides sampling evidence
    and the subset's exact mass remains open.

89. Build lower-row coefficients once for each prefix of a board
    whose columns all extend above the cut. Query them for each
    upper hole and occupied-cell group, then sum the products of
    upper and lower multiplicities. Bend verifies that the split
    budget and cell residue preserve the original acceptance test
    and the wide product has the exact natural value. A native
    boundary test hit the compiler's 48-bit immediate limit when
    used as a single limb multiplier. Splitting each 37-bit digit
    into 11-bit chunks kept the intermediate calculations in range.

    The native join agrees with enumeration of all 65,536 layouts
    at 4×4. It found 2,488 completions at a ten-hole cap, with
    1,388 and 1,100 in the two assignments to a lower fixed bit.
    At three holes it found 192. The 10×20 lower-row exercises
    agree with exact independent polynomial coefficients for each
    parity at an 85-hole cap. The test also rejects a contradictory
    prefix, returns zero above budget and checks a 185-bit product.
    On a sampled excluded 10×20 roof, fixing all top-eight cells
    gave 31,011,894,081,729,429,635,262,629,583,166,250 lower
    completions. The segmented count, direct profile count, and
    independent row-pattern calculation agreed, including both
    assignments of a lower cell. Varying six upper cells below
    their columns' top five bits produced 64 roof classes. In a
    native A/B/B/A pilot, both methods returned the same sum over
    1,024 class queries. Rebuilding each class took 0.59 s CPU
    and 9.916 billion instructions. Reusing the lower table took
    under 0.01 s CPU at the timer's resolution and 56.4 million
    instructions. Peak memory footprint was 1.14 and 1.20 MiB,
    respectively. This measures the count after fixing the
    upper class and excludes aggregation and rank/select.

    The aggregate upper counter, array transfer proof and dense
    rank/select for this subset remain open. All 82 ordinary checks,
    both standard negative controls and the native probes passed.
    Dropping the upper occupied-cell contribution from the residue
    test failed the focused proof. The independent optional verdict
    could not run without Lean 4.34.0.

90. Prove upper-eight invariance for playable boards whose ten
    columns are all at height 17 or higher, then count excluded
    10×20 completions using only the upper-byte choices for each
    column-major prefix. The reference counter checks row coverage,
    full rows and the actual roof predicate on the upper
    representative, and passes the spectrum by holes and parity
    to the shared lower counter. Bend checks that visiting two
    groups of choices sequentially threads exactly the same
    accumulator as visiting their concatenation.

    At an 85-hole cap, an independent direct scan of all 1,048,576
    choices for the final column gave 323,602 excluded completions
    after nine fixed columns. The two next-bit counts were 155,289
    and 168,313. The upper producer matched all three and returned
    exact zero for an incompatible tall-column prefix. At eight
    fixed columns it counted 45,325,991,820 exclusions in 0.53 s CPU.
    At 144 fixed bits it counted 2,523,148,557,947,938 exclusions
    in 8.38 s CPU with a 1.23 MiB peak memory footprint. Both
    145-bit prefixes summed to the parent count. These are fixed
    prefix workloads. The empty prefix is deferred by the leaf
    allowance. Its raw Cartesian product has 240^10 choices.
    There are only 64 distinct height and upper-five-bit symbols
    per column, and placement windows span at most four columns.
    A full count still needs to combine equivalent partial words
    while preserving row coverage and the canonical prefix order.
    An A/B/B/A scratch pilot with the first seven columns fixed
    memoized roof decisions by the three remaining height and
    upper-five-bit symbols. At 144 fixed bits both paths gave the
    same count. The cached path used 0.10 s CPU and 1.76 billion
    instructions, versus 8.23–8.43 s and 122.06 billion for the
    guarded reference. Peak memory footprint was 3.27 MiB versus
    1.22 MiB. This pilot shares classification work for a fixed
    left context. Full-state aggregation remains open.

    All 85 ordinary checks, both standard negative controls and
    the native probes passed. A scratch mutation that counted an
    empty choice list as a leaf failed the split law. The independent
    verdict did not run because Lean 4.34.0 is unavailable.

91. Compile the canonical roof candidates by origin and check
    each four-column window when its last column arrives. The
    compiled plan agrees with the original scan at each origin,
    and any hit allows a branch to stop. Bend verifies that
    scanning the ten origins gives the original candidate result,
    that the rolling sequence including the three padded right-wall
    windows matches it, and that four ceiling states detect exactly
    a second occupied run. A separate law checks that accumulating
    only cell parity preserves the upper residue after each column.

    The native upper counter now keeps three columns, the ceiling
    state, row coverage and intersection, holes, and cell parity.
    It reproduced the direct fixture and both next-bit counts.
    A/B/B/A on the 144-bit prefix returned 2,523,148,557,947,938
    for every run. CPU time was 8.43–8.48 s for the guarded
    reference and 1.67 s for the rolling counter, with the same
    1.22 MiB peak memory footprint. At seven complete columns,
    the rolling counter and the earlier fixed-context cache both
    returned 34,920,648,410,017,019. The rolling run took 17.21 s
    CPU with a 1.23 MiB peak, and the cache took 2.70 s CPU with a
    3.27 MiB peak. Counting still uses the bounded branch traversal.
    Exact state merging and the empty prefix count remain open.

    All 86 ordinary checks, both standard negative controls and
    the native probes passed. A scratch mutant that dropped the
    origin-9 wall check failed the rolling proof. The independent
    verdict reached the 10 CPU second limit.

92. Count rolling upper cursors in two bounded hash tables,
    adding the multiplicities of paths arriving at the same
    complete state. Table slots are capped at three-quarters
    occupancy and 128 probes per insertion. A separate allowance
    charges outgoing byte transitions. Exhaustion returns
    `Deferred`. Geometry representatives keep the exact column
    height and upper five bits, while row coverage, holes and
    parity still observe each original byte.

    Bend checks that a successful state comparison gives full
    cursor equality, that every selected representative meets
    the existing roof equivalence premises, and that weight
    addition preserves counts for all continuations of a cursor.
    Native fixtures exercise an actual merge of two different
    bytes, a forced hash collision, both resource cutoffs, and
    the previous eight- and nine-column prefix counts. A mutant
    omitting cell parity from equality failed the cursor law.

    On the seven-column prefix, both raw and normalized hashes
    returned 34,920,648,410,017,019. Normalization reduced the
    largest table from 44,032 to 13,184 states and transitions
    from 10,625,527 to 3,202,807. CPU time was 18.67 s raw and
    5.88 s normalized, with roughly 33.4 MiB peak footprint
    for either. The earlier streamed reference used 17.21 s
    and 1.23 MiB. The six-column prefix deferred after
    1,946,776 transitions and 765,064 states at depth 20.
    The empty prefix deferred after 159,733 transitions and
    92,684 states at depth 17. Raising the probe allowance to 512
    in a scratch run still deferred both cases at the load limits
    of 786,432 and 98,304 states. A separate scratch grouping of
    equal geometry choices kept the seven-column result and state
    count and reduced CPU time to 4.41 s. It left layer width
    unchanged. The count for broad prefixes, complete array
    correspondence, and bit-width savings remain open. All 88
    ordinary checks, both negative controls and the native probes
    passed. The optional verdict could not start without Lean
    4.34.0.

93. Index roof layers by geometry and carry the exact hole and parity
    counts in sparse bins. The two layers each cap the number of
    occupied slots, the number of bins and the length of a probe.
    The transition fuel remains separate. Terminal rejects skip
    the coefficient shift.

    Bend checks key equality, the projection of each window and
    successor, agreement of the full and projected terminal tests
    under the hole cap, and parity agreement with the cursor.
    It also checks the sum and shift of every coefficient for
    arbitrary lists of bins. Native controls cover equal-key
    insertion across different hole counts and parities, a forced
    collision, and all three storage and work cutoffs in the fixture.

    For the seven-column prefix, both versions returned
    34,920,648,410,017,019. Transitions fell from 3,202,807 to
    845,047. Peak keys fell from 13,184 to 3,456 with 13,184
    peak bins. Paired native runs used 5.82–5.91 s user CPU
    before and 1.82 s after, with 33.4 and 34.3 MiB peak
    footprint respectively.

    The six-column prefix returned 12,908,185,896,768,686,282,195
    in 53,959,926 transitions, with 220,672 peak keys and
    1,158,144 peak bins. It used 97.89 s user CPU and about
    343 MiB peak footprint. Fixing the next bit to zero and one gave
    7,519,658,187,188,893,369,438 and 5,388,527,709,579,792,912,757,
    which sum to the unsplit count. This is a native partition
    check on the fixture. The empty prefix still deferred at
    depth 17 after 216,237 transitions, and at depth 20 after
    1,733,750 transitions with 763,381 peak keys and about
    344 MiB peak footprint. A general proof of the native
    arrays and prefix counts, the retained codec and any
    bit-width savings remain open. All 89 ordinary checks, both
    built-in negative controls and the native suite passed.
    Bend rejected scratch mutants that removed the parity
    swap or dropped the right odd coefficient. The optional
    verdict requires the unavailable Lean 4.34.0 kernel.

94. Replace the geometry's five-bit slice with a guarded capped top run.
    A column keeps its height and up to five consecutive filled cells
    from the top. Each check compares geometric fit and, when the lane
    fits, the residual drop distance relative to the proposed shift.
    The original column is used when the check fails. Bend checks
    coverage of all canonical shape lanes and all possible shifts,
    then applies the checked per-lane equality to the original window
    candidate test. The unmodified byte still determines the row
    observations and the hole and parity charges. The guard passed
    all 240 upper-byte options in the native fixture.

    The six-column result stayed 12,908,185,896,768,686,282,195.
    Transitions fell from 53,959,926 to 1,393,686 and CPU time from
    97.89 s to 2.32 s under the same table depth. Peak footprint
    fell from about 343 to 261 MiB. The seven-column fixture stayed
    exact and fell from 1.82 to 0.22 s CPU. The three-column
    fixture, with 60 fixed bits, returned
    7,213,751,262,199,923,152,454,759,722,830,871,403,514 in
    15.75 s CPU at depth 18 using about 117 MiB peak footprint.

    The empty prefix still deferred at depth 17. In a depth-20
    experiment it used 16,997,894 transitions before it reached
    the default bin budget. Raising that budget from two to six
    bins per table slot in scratch reached the 140 s CPU cutoff
    at about 903 MiB peak footprint. Both first-bit shards also
    reached the 155 s CPU cutoff, at about 880 and 784 MiB.
    Neither returned a count.

    A scratch pass evaluating placement eligibility once per
    representative and then threading all its original byte
    choices kept the three-, six- and seven-column counts.
    The three-column query used 12.62 s CPU against 15.75 s for
    the checked-in path. This pilot leaves the table and bin
    limits unchanged and the grouped path remains experimental.

    All 90 ordinary checks, both built-in negative controls and the
    native fixtures passed. Bend rejected scratch mutations
    that bypassed the guard or identified two distance outcomes.
    The optional verdict reached the 10 CPU second limit. Lean
    4.34.0 is also absent from the installed toolchains. The global
    exact count, native array correspondence, retained ID path
    and bit-width savings remain open.

95. Check a placement once per column representative and retain the
    original byte choices under it. Bend checks that summing any
    contribution of a representative and labeled byte gives the
    same total before and after grouping. It separately checks the
    byte count stored for fuel accounting. The runner can set a
    separate limit on bins while using bounded table depth and fuel.

    Native fixtures and the three-, six- and seven-column counts
    agreed with the previous counter. The three-column case fell
    from 15.75 to 12.70 s CPU with about 117 MiB peak footprint.
    A scratch alternative further combined repeated charges once
    both row summaries had reached their final values. It matched
    these fixtures and used 4.71 s CPU on the three-column case.
    That alternative has no checked equivalence yet.

    The 10×20, 85-hole empty-prefix run at depth 20 and eight bins
    per slot reached 258,603,361 transitions in 461.75 s CPU. Its
    last successful insertions held 734,607 keys and 8,388,600
    bins, just below the bin limit. The process used about 1.7 GiB
    peak footprint and returned `Deferred` with no exclusion
    count. The current structural counter put the exact 197-bit
    break-even removal at
    1,025,780,179,502,606,932,482,784,892,578,127,985,167,081,899,956,088,477,932
    IDs, approximately 0.508081% of structural capacity. The
    retained capacity and fixed-width savings remain open.

    Two depth-21 scratch runs each allowed 16,777,216 bins per
    layer and two billion transition units. The grouped baseline
    reached its 1,200 CPU second limit at about 2.59 GiB maximum
    RSS. The alternative with combined charges reached its 900 CPU
    second limit at about 2.18 GiB maximum RSS. Neither returned a
    count. A separate Bend check proved that multiplying every
    weight by the multiplicity preserves the hole and parity index.
    The proof for combining raw-byte contributions in that shortcut
    is still open.

    All 91 ordinary checks and the native suite passed. The
    grouping and fuel laws rejected scratch mutations that
    dropped a byte or failed to increment the group size. The
    optional kernel check requires the unavailable Lean 4.34.0.

96. Remove upper-row summaries from the roof count and restore their
    constraints through separate masked passes. The relaxed keys
    keep the placement windows and the separated-run state. Bend
    checks the projection, terminal gate, weighted union bound,
    exact one-row subtraction, and the retained capacity interval.

    For the 10×20, 85-hole key, two native variants agreed on the
    relaxed total and all 16 individual row penalties. Summing the
    penalties and subtracting gives the exclusion interval
    `[2640022314062339204852346414304571444106051511907937037898,
    2687751078054447963528337624884949834827512441368223754272]`.
    Both endpoints put the retained count at a minimum fixed-width
    size of 197 bits, down from 198. The removal fraction lies
    between 1.307634% and 1.331275% of the structural count.
    The serial `roof-bound` command reproduced the interval in
    294.48 s user CPU with about 239 MiB peak footprint. A scratch
    variant combining identical charges completed the 17 native
    queries in 114.01 total user CPU seconds.

    Bend checks that combining the prefix masks and uniform-row
    masks accepts the intersection of their byte sets. The exact
    row-correction recursion agrees with the existing eight- and
    nine-column prefix fixtures, which return 45,325,991,820 and
    323,602. The charge-combining variant also matches the three-
    and six-column counts in 4.37 s and 0.39 s CPU. The two children
    of the three-column prefix sum to the exact parent count.

    The charge-combining prototype completed the exact empty-prefix
    correction in 579.59 s CPU at about 200 MiB peak footprint. It
    reported an exclusion count of
    `2640471081675413486930183749282820986927611683106221099012`
    and a retained count of
    `199252564630200977888297862685940632313514844439698971791592`.
    The checked-in `roof-exact` separately reproduced both integers
    in 786.51 s CPU with approximately 201 MiB maximum RSS. The
    count falls inside the independently reproduced interval and
    removes 1.307856% of structural capacity. This completes the
    native empty-prefix count for this family and key.

    A separate scratch run reused the same upper spectra and
    applied lower-row coefficients for three hole budgets. Native
    capacity arithmetic returned these intervals.

    | Hole cap | Excluded share | Structural bits | Retained bits |
    | --- | --- | --- | --- |
    | 84 | 1.203725–1.226307% | 197 | 197 |
    | 85 | 1.307634–1.331275% | 198 | 197 |
    | 90 | 1.866152–1.896051% | 199 | 198 |

    All 92 ordinary checks, both built-in negative controls and
    the native suite passed. Focused mutants omitting a penalty or
    erasing the ceiling run state failed checking. Independent
    kernel verification requires the unavailable Lean 4.34.0.
    Native masked-array and prefix correspondence, the dense
    retained format, and setup and round-trip throughput for that
    format remain open.

97. Add the opt-in wide roof ID format. The shared branch asks
    for one exact exclusion count and derives the other child by
    subtraction. The checked branch law covers the runtime guards,
    both right-child counts, and their digit bounds. The retained
    subtraction law uses the same arithmetic for a prefix's ID
    capacity. Both laws assume exact canonical input counts.

    Use direct upper-byte enumeration for at most 65,536 candidate
    assignments within fuel. In the row-correction path, skip
    penalties for uniform rows contradicted by an already fixed cell.
    The original correction and small direct counter still agree on
    the nine- and eight-column fixtures.

    `make codec-roof-dense` checks the nine-column prefix at the
    10×20, 85-hole key. Of 407,356 structural layouts, 323,602
    are excluded and 83,754 retained. The first and last IDs
    round-trip, the all-occupied final column has ID 83,753, and
    the excluded board and out-of-range and noncanonical IDs
    are rejected. Inconsistent arithmetic and fuel exhaustion yield
    their expected outcomes. A scratch mutant that used the entire
    structural count as the right-child count failed the branch proof.

    The native A/B/B/A benchmark used the same six boards on each
    side, with four runs per format. The nearest prefix fixes nine
    columns. The wider prefix fixes eight; its measured boards
    share the same ninth column, with three low and three tall final
    columns. All batches round-tripped.

    | Fixed columns | Format | Setup | Encode six | Decode six | Max RSS |
    | --- | --- | ---: | ---: | ---: | ---: |
    | 9 | Structural | 0 ms | 0 ms | 1 ms | 1.78 MiB |
    | 9 | Roof | 0–1 ms | 4–5 ms | 5 ms | 1.94 MiB |
    | 8 | Structural | 0–1 ms | 2–3 ms | 3–4 ms | 1.84 MiB |
    | 8 | Roof | 112–113 ms | 718–721 ms | 719 ms | 1.97 MiB |

    Timings use machine-clock millisecond resolution. Max RSS is
    the largest process peak across each set of four runs. This
    measures prefix-local queries. The main observed cost is repeated
    exclusion counting as the query walks through the wider prefix.
    Full-root query costs and universal rank/select correspondence
    remain open. All 94 ordinary checks, both negative controls, and
    the roof native suites passed. The independent verdict needs
    Lean 4.34.0. Receipts are in `artifacts/codec/roof-dense/`.

98. Route intermediate products through the existing merged
    counter before falling back to row correction. Keep direct
    enumeration for products up to 1,024. The two first-bit
    children of the eight-column fixture agree with independent
    direct counts of 29,191,975,877 and 16,134,015,943. Their sum
    is 45,325,991,820.

    The same A/B/B/A six-board workload at eight fixed columns
    took 9–10 ms to prepare, 177–178 ms to encode and 176–178 ms
    to decode. Relative to the direct backend in iteration 97,
    preparation was about 11× faster and queries about 4× faster.
    Maximum RSS rose from 1.97 MiB to 2.25 MiB. At nine fixed
    columns, setup took 1 ms and each batch took 4–5 ms at
    1.95 MiB maximum RSS. The eight-column structural baseline
    still took 2 ms to encode and 3–4 ms to decode. The repeated
    prefix queries dominate the cost and no full-root latency
    follows from this fixture. On one profiled path, the first
    eight zero-child queries took 21 of 30 ms. See
    `medium-bench.log` and `walk-profile.log` in
    `artifacts/codec/roof-dense/`. All 94 ordinary checks, both
    negative controls, and both roof native targets passed.

99. Check the complete native encoder and decoder against the
    same retained reference. The two walks share a recursive
    interval and leaf invariant. The fork proof derives the branch
    decision and retained weight from an exact zero-child receipt
    and canonical parent counts. It takes evidence for both child
    walks. The decoder proof covers every canonical ID, including
    IDs outside the public capacity. The encoder proof covers both
    missing words and the numeric value of each returned ID.

    The native code skips subtracting a zero offset when selecting
    the zero child and skips adding zero when ranking that child.
    Four runs on each side of the eight-column benchmark had
    overlapping timings (176–180 ms for each six-board batch)
    and at most 2.27 MiB maximum RSS. Recounting prefixes remains
    the dominant cost on that workload. In isolated scratch
    checks, changing the selected right bit or dropping the
    right child's rank offset failed the relevant proof.

    The exhaustive native fixture fixed 186 bits and compared all
    16,384 completions to the direct catalog and roof predicates.
    It checked rejection for every omitted suffix, and both the
    expected consecutive rank and the decoded word for each of the
    2,036 retained suffixes. The reported capacity was 2,036,
    with zero disagreements in 12.85 s wall and 1.97 MiB maximum
    RSS. Run `make codec-roof-dense-exhaustive`. Native receipts
    are in `artifacts/codec/roof-dense/` under `walk-*.log`.

    At seven fixed columns, a separate six-board probe took
    134 ms to prepare, 3.62 s each to encode and decode, and
    18.31 MiB maximum RSS. The structural probe took 2 ms, 25 ms,
    and 43 ms, respectively. Prefix counting remains the cost
    center as fewer columns are fixed.

    A scratch Bend law checks that the adaptive counter gives zero
    exclusions at prefix `0000` for every hole cap and fuel at
    10×20. The prefix means the first column is shorter than
    17 and occupies the first contiguous ID interval. At hole
    cap 85, the structural counter puts 8.6318203% of the whole
    structural ID space in this interval. The two counts used
    0.24 s user CPU at 1.97 MiB maximum RSS. Both interval
    endpoints decoded to the same boards as the full structural
    codec and re-encoded to their original IDs. The three queries
    per endpoint took 33.92 s total user CPU at 2.42 MiB maximum
    RSS. This is a candidate shortcut for leading full-root IDs.
    The measurements and scratch law are retained with the other
    native receipts.

    The full retry passed all 96 ordinary checks and both negative
    controls. An unchanged cap-rank proof hit the CPU limit on the
    first suite and passed on its standalone retry. The two roof
    native targets and exhaustive audit passed. Independent kernel
    verification requires the unavailable Lean 4.34.0.

    These laws need corresponding prefix counts and terminal
    decisions for the actual plan. Universal native counter
    correspondence and an eleven-digit bound on encoder output
    remain open.

100. Open the first full-board interval without running the roof
     counter. Its prefix is `0000` in the established column-major,
     top-first order. The new root handle can encode and decode
     inside the interval before preparing the full dense plan.
     The full plan remains available lazily using the caller's fuel
     and can be retained with `warm`.

     Bend checks that the exclusion counter returns exact zero for
     the prefix at every hole cap and fuel and that the optimized
     setup returns the same plan as ordinary dense preparation at
     that prefix. With the established suffix readiness conditions,
     the native operations give the root reference assignments
     throughout the interval. The upper-bound branch passes
     the original canonical ID to the full decoder. A scratch
     mutation that prepended a one in place of the first zero
     failed the ordering proof.

     The 85-hole native fixture opened in 250 ms at zero roof fuel.
     It matched both interval endpoints against the full structural
     codec, re-encoded their original IDs, and sent the exact cut
     and a word outside the prefix to the deferred full counter.
     It also rejected noncanonical digits and an unsupported shape.
     The interval holds 8.6318203% of structural IDs at this key.
     The isolated probe opened in 247 ms and reached 2.47 MiB
     maximum RSS. Decoding ID zero took 7.76 s. The last ID
     took 5.77 s each to encode and decode. Structural counting
     still dominates near the full root. All 98 ordinary checks,
     both negative controls, and the native endpoint entry passed.
     Receipts are in `artifacts/codec/roof-leading/`.

101. Decode ID zero in the leading interval using the ordinary
     rank of the all-zero suffix. When that rank is zero, the
     checked reference rank/select inverse gives the requested
     word. A missing, deferred, unsupported, or nonzero rank
     leaves the ordinary suffix decoder in charge. The native
     leading selection theorem still holds for every canonical ID.

     On the same 85-hole endpoint workload, decoding ID zero
     went from 7,761 ms to below the timer's 1 ms resolution after
     opening. Open time was 248 ms and the last ID took 5,747 ms
     to decode and 5,769 ms to encode. Maximum RSS was 2.59 MiB
     across the isolated run. The last-ID latency still reflects
     repeated structural counting. All 98 ordinary checks, both
     negative controls and the native leading target passed. The
     wrong-word mutation failed the zero recovery proof.

102. Close the public encoder digit budget under the existing
     interval and capacity premises. The native rank walk
     preserves canonical digits with one extra slot per traversed
     bit. The reference puts every successful rank below the
     retained capacity, so a checked digit comparison reduces the
     loose arithmetic bound to the public eleven-digit limit.
     Both inverse laws now use the actual native entry points.
     Under the same premises, decode recovers every admitted
     board from its rank and encode recovers the original
     canonical digits of every decoded ID. Canonical digit
     comparison proves equality of the representations from
     equality of their numeric values. The remaining obligation is
     to build those premises for every prefix of an actual native
     plan. A scratch law checks that intersecting any two masks
     filters the existing upper-byte options by the new mask,
     with byte order and weights preserved. The proof is in
     `artifacts/codec/roof-leading/MaskRefinement.bend`.
     The full retry passed 99 ordinary checks and both negative
     controls after an unchanged roof proof hit the CPU limit.
     That proof also passed its standalone retry. Native leading
     and exhaustive suffix checks passed. Independent kernel
     verification requires the unavailable Lean 4.34.0.

103. Connect production roof prefix masks to physical board
     observations. The native splitter consumes exactly the
     supplied top-first bits of each column and hands the next
     column the remaining suffix. Its required and forbidden
     masks accept exactly those observations on the full board.

     The packed mask test factors at any row, including the cut
     after row 11 used by the native upper and lower counters.
     The lower coefficient builder sees exactly the forced and
     free cell counts obtained by reading the physical row.
     Intersecting an upper mask with another mask filters the
     existing bytes, preserving order and weights. The actual
     row-correction schedule applies this operation to each
     column, including conflicting or vacuous masks. These laws
     connect inputs to the counter. The histogram updates and
     weighted coefficient accumulation still need universal
     correspondence. A one-row displacement in the
     splitter and a dropped forbidden mask in the row schedule
     both failed their corresponding checks.

     A scratch A/B/B/A run reused and refined the option lists
     during row correction at the seven-fixed-column fixture.
     All four runs round-tripped the same six boards. The
     baseline took 3,605–3,615 ms to encode and 3,604–3,655 ms
     to decode. Incremental filtering took 3,590–3,610 ms
     and 3,598–3,605 ms. Retired instructions remained within
     0.03% and maximum RSS was about 18.3 MiB. The measured
     instruction counts did not justify adopting the prototype.
     All 100 ordinary checks and both negative controls passed.
     Receipts are in `artifacts/codec/roof-prefix/`.

104. Connect the upper row partition to the executable wide
     correction. For a single row, exact canonical receipts
     for the relaxed, empty, and full counts give an exact
     canonical mixed-row count. Bend checks that the two
     penalty counts add within the relaxed total, that the
     native range guard accepts, and that wide subtraction
     returns the reference mixed-class weight. The mutation
     that omitted the full-row penalty failed the proof.

     The production wrapper uses the same native radix. The
     proof parameterizes it to reason about each limb without
     expanding the large radix. The upstream histogram and
     coefficient proofs must still establish that the native
     receipts describe the intended weighted class at every
     recursive restriction.

     All 101 ordinary checks and both negative controls
     passed. The native count fixtures passed, and exhaustive
     dense rank/select across the 14-bit suffix retained
     exactly 2,036 boards with zero failures. The independent
     kernel verdict requires Lean 4.34.0, which is unavailable
     here. Receipts are in `artifacts/codec/roof-prefix/`.

105. Check the shared native histogram deposit. The proof
     shows that reading a bin returns the original table
     and its old value, and that adding a contribution
     rewrites only the selected leaf. The checker rejected a
     mutation that wrote the deposit to the neighboring bin.

     The law uses the native masked address. Proving the
     coefficient ranges and lifting the update through both
     loops are separate steps. An attempted direct
     specialization of the generic proof with the large
     fixed digit radix exceeded Bend's normalization stack.
     All 102 ordinary checks and both negative controls passed.
     Receipts are in `artifacts/codec/roof-prefix/`.

106. Verify the direct upper histogram's terminal deposit and
     the address arithmetic shared by the small counting
     arrays. Every candidate byte under any prefix masks carries
     at most seven holes. Advancing the cursor through at most
     ten bounded bytes therefore spends at most 70 holes. The
     terminal guard supplies the tighter configured cap, and an
     accepted completion increments the masked leaf for its
     reserved hole and parity address. The complete small address domain checks the
     native depth calculation for up to 201 requested slots and
     the selected logical position at all depths through eight.
     The actual allocator builds a perfect tree and its size
     agrees with the routing width. Mutations that dropped
     parity or incremented the slot index failed checking.
     The word traversal and weighted merge still need to lift
     these local results through their loops.

     A scratch lower-cache prototype replaced repeated suffix
     scans with one reverse pass at the row residue stride.
     It matched the native band fixtures, and all four runs of
     the 85-hole seven-fixed-column benchmark round-tripped the
     same six boards. Baseline encoding took 3.67–3.81 s and
     decoding took 3.65–3.74 s. The prototype took 3.74–3.78 s
     and 3.75–3.80 s, respectively. Retired instructions fell
     by 0.04% and peak RSS was 18.30 MiB on both sides. Those
     results did not justify adopting the prototype.

     A second prototype tracked the first and last occupied
     hash slot in each merge layer and skipped the empty ends
     in the same scan order. The merge fixtures passed, including
     the exact prefix counts and the table and transition budget
     cases. On the same seven-column A/B/B/A workload, encode
     fell from 3.65–3.66 s to 2.85 s and decode from 3.64–3.65 s
     to 2.85 s. Retired instructions fell by 24.4% and peak RSS
     stayed at 18.31 MiB. Native exhaustive rank/select
     checked all 16,384 suffixes and retained 2,036 with zero
     disagreements. A scratch Bend law checks that padding the
     ordered slot fold with empty entries leaves the result
     identical. Adoption still requires tying the occupied
     span and native array scan to that fold.

     The new entries passed under the existing per-entry limits.
     Across the full run and retries, 98 of 103 ordinary entries
     and both negative controls passed. The unchanged roof board,
     top and class entries and cap rank and select entries hit
     the CPU limit. Three other timed-out entries passed when
     retried with concurrent Bun JIT disabled. The independent
     verdict remains pending on Lean 4.34.0. Receipts and scratch
     sources are in `artifacts/codec/roof-prefix/`.


107. Use the occupied span in the production merge counter.
     Each layer tracks the inclusive first and last occupied
     address. Inserting a new slot covers it and preserves the
     bounds for previous writes. Replacing an existing bin
     keeps that span. The scan traverses the same increasing
     addresses between those endpoints. Bend proves the exact
     native equality with the full scan given read witnesses
     for the open ends and the interior, including the final
     budget and cutoff status. It also checks that the actual
     fresh layer supplies all-open read witnesses. Deriving the
     witnesses after arbitrary native writes is still open.

     Native count and rank/select fixtures passed. The merged
     singleton span stayed at its one address and a collision
     at the last slot wrapped to the first, covering both.
     The 14-bit exhaustive suffix fixture retained 2,036
     boards with zero disagreements. Mutations that changed
     the starting address or used the wrong lower bound failed.

     A/B/B/A on the final code used the same six boards at the
     10×20, 85-hole key with seven fixed columns. Encode fell from
     3.54–3.55 s to 2.76 s per batch and decode from 3.54 s to
     2.78–2.79 s. Retired instructions fell by 24.6% and peak RSS
     was about 18.34 MiB on both sides. Setup took 131–143 ms
     before and 115–128 ms with the span. The separate six-fixed-
     column merge count fell from 1.70 s to 1.48–1.49 s user CPU,
     with about 262 MiB peak RSS on both sides. Its exact count,
     transition use and peak table size matched byte for byte.
     Both children and the bounded root cutoff also matched.

     All 104 ordinary Bend checks and both negative controls
     passed. Native fixtures and benchmarks are recorded in
     `artifacts/codec/roof-prefix/`.

108. Prove exact observations before and after native array writes.
     The actual `Array.set` replaces exactly the selected leaf.
     The actual histogram deposit applies its combine function at
     that leaf. Reads of other leaves retain their previous values
     and both writes preserve the runtime array width. The laws
     cover arbitrary native addresses, including indices that
     alias under the array mask. The proof builds a reusable
     immutable tree view while the runtime uses the affine array.
     The logical position proof must still cover the full supported
     merge depth before these laws can establish all-open extremes
     for every constructed layer.

     All 105 ordinary Bend checks and both negative controls
     passed. A scratch mutation that reversed the value rule for
     matching and distinct leaves failed the pointwise proof.
     Receipts are in `artifacts/codec/roof-prefix/`.

109. Verify native logical routing symbolically through depth 31.
     For every 32-bit input, masking produces a position inside
     the tree. The native scan chooses that numeric position.
     An in-range input keeps its value through masking. On a
     perfect array, two in-range addresses reaching the same
     leaf must have equal numeric positions. The allocator
     supplies a witness of perfect depth, and the recovered
     width agrees with that depth.

     The argument splits an address at the next high bit.
     The left step keeps the reduced word. The right step
     subtracts exactly the half-width and adds that offset
     to the logical position. This replaces the older finite
     proof enumerating address positions through depth eight.
     The requested-slot allocation check still covers 201 slots
     separately. Native sets and histogram deposits preserve the
     perfect-tree witness. The merge-layer invariant must still
     establish the actual layout and probe address bounds and
     carry the read witnesses through successive writes before
     applying the scan proof end to end.

     The focused check fell from 5.88–6.77 s wall time to
     0.93–0.96 s in an interleaved comparison. The final module
     checked in 0.95 s. An isolated mutation adding one to the
     right-branch offset was rejected. All 105 ordinary entries
     and both negative controls passed across the default check
     and retries. The initial check hit the 10 s CPU limit on
     the merge module, and the continuation hit it on the
     aggregate examples. Both entries passed within the same
     limits on retry. Receipts are in `artifacts/codec/roof-prefix/`.

110. Verify the production merge layout and wrapped probes.
     For each depth through 31, the layout has exactly the
     corresponding power-of-two capacity and low-bit mask.
     Both the shared seed address and the insertion loop's next
     probe are in range, including a probe started at an arbitrary
     native word. The supported counter uses depths one through 20.
     An isolated mutation that removed the next-probe mask failed
     the exact bound. The native collision, aggregation, capacity
     and exact-count fixtures passed. The six-fixed-column run
     reproduced its count, transition tally, and peak table size
     byte for byte. The suite passed all 106 ordinary checks
     and both negative controls after an isolated retry of the
     aggregate examples under the same CPU limit. Receipts are
     in `artifacts/codec/roof-prefix/`.

111. Establish open reads at the edges of native merge layers.
     A fresh layer reads open everywhere. The actual seeded layer
     reads open at every in-range address outside its singleton
     span. For a successful insertion, an in-range address outside
     the widened span is distinct from the edited address and was
     also outside the previous span. Its previous open read is
     preserved. Replacing coefficients at a covered address
     preserves open reads outside the unchanged span. These laws
     use actual `Array.get`, `place`, and `replace_weights`; the
     immutable array snapshot occurs only in the proofs.

     A used probe observed in an in-range slot must be covered
     whenever all outside observations are open. The full probe
     loop still needs to supply its prior open-read witnesses.
     A checked scratch model builds a reusable certificate of
     outside-open reads from an actual fresh layer and looks up
     the certificate at any in-range U32 address. It also checks
     how to collect consecutive open-read witnesses from a
     certified pointwise rule. Preservation across complete
     layer construction is still open.

     The native collision, exact-count and cutoff fixtures give
     the same output as iteration 110. The six-fixed-column
     count and work receipt also match. The proof rejected a
     mutation that wrote to the address after the recorded slot.
     All 107 ordinary Bend checks and both negative controls
     passed. Receipts are in `artifacts/codec/roof-prefix/`.

112. Verify the open-read certificate through the native probe loop.
     A fresh layer supplies a reusable certificate that each
     covered offset is either inside the span or reads open.
     Native address recovery allows this certificate to be used at
     any in-range probe. In an occupied slot, the exact native
     read and the certificate prove coverage when joining weights.
     A collision with a different key makes no write and recurses
     to the bounded next address. An empty slot uses the existing
     insertion law. Fuel exhaustion gives no layer. Together
     these cases preserve each read outside a successful result.
     The whole-table theorem gathers those results at every
     address, reusing the input shape and span bounds as proof
     data. Successful insertion preserves the perfect array
     shape and span bounds alongside the read certificate. The
     actual seed supplies the combined invariant, and fresh
     allocations supply the base open reads. A checked scratch
     proof extracts leading and trailing open ranges from the
     certificate and collects exact interior reads from the
     native array. The full layer-construction induction and
     composition with the scan equality remain open.

     The checked loop takes the coefficient addition as a compile-
     time template. The production wrapper uses the existing
     `Weights.add`. Abstracting addition avoids expanding the full
     codec radix when Bend compares the collision branch types.
     An isolated collision mutation that wrote to slot zero
     without updating the span failed the proof. The native
     collision, exact-count and cutoff fixtures matched. The
     six-fixed-column A/B/B/A run returned the same count and
     work receipt, with 1.52–1.53 s CPU before and 1.53 s after.
     Retired instructions differed by less than 0.03% and peak
     footprint by 16 KiB. All 108 ordinary entries and both
     negative controls passed. The aggregate examples reached the
     10 s CPU cap in the suite and passed on an isolated retry
     under the same limit. Receipts are in
     `artifacts/codec/roof-prefix/`.

113. Verify the grouped stage scan from a certified layer.
     The whole-table certificate supplies the prefix and suffix
     witnesses. An immutable proof view recovers the exact native
     reads of the occupied interval. The endpoint bounds
     partition the full table into these three ranges, including
     spans touching either array edge. An empty span uses the
     all-open case. The proof specializes to the production
     `scan_layer` entry with its actual grouped choices, and
     covers the full returned state and both cutoff variants.

     The checker rejected an isolated mutation starting the span
     one slot late. All 109 ordinary checks and both negative
     controls passed. The aggregate examples hit the 10 s CPU
     limit in the suite and passed on an isolated retry under
     the same limit. The runtime source is identical to iteration
     112.

     A separate scratch copy templates coefficient addition
     through the grouped scan. Its checked proofs establish that
     fresh and seeded layers are certified and that a grouped
     scan into a certified destination preserves the certificate
     whenever it returns a layer. Its native fixtures match the
     original counts and work receipts. The runtime template
     change and the complete layer-scheduler induction remain
     open. The scratch path is recorded in
     `artifacts/codec/roof-prefix/current-layer-ready.txt`.

114. Verify that grouped transfer preserves a destination layer.
     Fresh and seeded layers establish the same invariant. It
     includes the array shape, span endpoints and every outside
     read. The proof follows empty coefficients, occupied
     probes, individual bytes, blocked and admitted groups,
     native slot traversal, and budget cutoffs. When a scan
     yields another layer, that layer satisfies the invariant.
     The running histogram case has no layer to certify.

     Coefficient addition is now a compile-time template in
     the scan, instantiated by production with `Weights.add`.
     The checker rejected a mutant that discarded the destination
     span in the empty-coefficient branch. Native collision,
     cutoff and exact-count fixtures matched. Six-fixed-column
     paired runs retained the same count, fuel and peak sizes
     at 1.52–1.53 s CPU before and 1.53 s after, with identical
     peak footprint and overlapping retired instruction counts.
     All 110 ordinary checks and both negative controls passed.
     The aggregate examples passed in isolation after hitting
     the suite's 10 s CPU cap. Receipts are in
     `artifacts/codec/roof-prefix/`.

115. Establish full-table equivalence of the native merge query.
     The scheduler takes its stage scan at compile time. Both
     variants use the same stage schedule, seed, fuel handling and
     continuation. A middle stage returns a certified source for
     the induction on the remaining schedule. Empty schedules
     and both cutoffs preserve the exact receipt. The last
     stage's scan equality carries through the terminal spectrum
     and lower-band sum. The public query specializes the
     checked induction to the production `Weights.add`.

     Bend rejected an isolated mutant that discarded the span
     on resuming the next stage. The two scans returned identical
     native reports for six fixed columns and for a depth-three
     cutoff with eight fixed columns. The exact case counted
     12,908,185,896,768,686,282,195 completions with 1,393,686
     charged transitions. The deferred case reported 41
     transitions. Paired six-column runs used 1.52 s CPU before
     and 1.53 s after, with wall times of 1.56–1.57 s on both sides.
     Peak footprint rose by 16 KiB and retired instructions
     differed by less than 0.1%. All 111 ordinary checks and
     both negative controls passed. The aggregate examples hit
     the suite's 10 s CPU cap and passed in isolation under
     the same limit.

     Checked scratch laws identify the exact numeric bin edited
     by a native deposit and follow all even and odd deposits
     in a weighted spectrum under explicit bounds. A separate
     equality connects the generic emitter to `Weights.emit`.
     Direct composition with the native radix still hits the
     checker's evaluation-stack limit. The general weighted-count
     correspondence remains open. Receipts are in
     `artifacts/codec/roof-prefix/`.

116. Verify weighted emission at an exact histogram bucket.
     For in-range native addresses, the physical deposit and
     replacement tests agree with numeric slot equality. The
     emission proof follows both
     writes for every sparse term, including repeated terms
     at the same hole and parity index. At a symbolic positive
     radix, the read value increases by exactly the reference
     coefficient. The native emitter uses the same two-write
     loop instantiated with `Digits.add`.

     The terminal allocation always covers the at-most-142
     reserved slots at depth eight or less. If the input hole
     bound plus the column charge is at most 70, the actual
     cap and shift supply valid addresses for every emitted
     parity pair. Shifts preserve the increased geometric
     bound, and coefficient merges preserve a shared bound
     for any digit radix. The native loop must still carry
     those bounds through every stage. Direct composition
     with the fixed production radix hits the checker's
     evaluation-stack limit.

     An isolated mutation that moved the odd write by one slot
     failed the read proof. Native exact-count and cutoff
     fixtures reproduced their previous reports. The paired
     six-fixed-column workload ran at 1.53–1.54 s CPU before
     and 1.54 s after with identical peak footprint. All 115
     ordinary checks and both negative controls passed. The
     aggregate examples passed in isolation after hitting the
     suite's 10 s CPU cap. A checked scratch proof relates
     terminal term extraction to the
     ordered reads and decodes the hole/parity address by
     division and remainder. Separate checked scratch proofs
     preserve byte bounds under grouping and bound the actual
     prefix-derived schedule to ten stages. Receipts are in
     `artifacts/codec/roof-prefix/`.

117. Verify terminal readout and bound the native stage schedule.
     The actual finisher returns the ordered even and odd reads
     for each hole count through the smaller of 70 and the cap.
     It omits zero entries, preserves remaining fuel and peak
     sizes, and excludes the array's padding. Quotient and
     remainder by two recover the same hole/parity addresses
     used by emission. The terminal read law proves both
     unsigned conversion and native routing for an admitted
     index at the production allocation depth.

     The prefix masks and column options produce at most ten
     native stages. Grouping preserves the hole bound of each
     original byte, so a shared geometry representative leaves
     the per-byte charge unchanged. The whole-layer geometric
     induction is still open. An isolated mutation swapping
     the quotient and remainder labels failed the readout law.
     Runtime source is unchanged. The first 115 ordinary entries
     passed in sequence. The aggregate example reached the 10-second
     CPU limit with concurrent JIT disabled, then passed in isolation
     with the default environment under the same caps. Both negative
     controls passed. Receipts are in `artifacts/codec/roof-prefix/`.

118. Verify the native insertion effect and layer hole support.
     Each successful probe yields one in-range address, its
     exact prior value, the open or matching-key condition,
     and equality to one update with the actual replacement
     spectrum. Generic pointwise array laws carry predicates
     through native reads and writes. The fresh and seeded
     layers have bounded hole labels, and the actual native
     offer preserves the bound. An intermediate column transfer
     advances it by at most seven, and the same shift fits the
     terminal histogram when the total bound is at most 70.

     The geometry merge now shares its traversal across native
     and symbolic digit addition. This lets Bend check label
     support using native addition without expanding the fixed
     radix. Numeric mass at that radix remains open. The native
     fixtures matched the prior build, including the six-column
     count, 1,393,686 transitions and peak table sizes. The
     A/B/B/A trial used 1.49 s CPU on both baseline runs and
     1.48–1.51 s on the candidate, with about 262 MiB RSS in
     both builds. A separate short-circuit terminal candidate
     matched the same receipts and showed no clear speed gain
     at six fixed columns. The three-column comparison hit its
     CPU cap before all paired runs, so the candidate was left
     out.

     All 119 ordinary entries passed. The default run reached the
     10-second CPU limit at the upper-counter proof. The remaining
     entries passed with concurrent JIT disabled and the aggregate
     example passed with the default environment, under the original
     caps. The proof index and both negative controls passed. A
     changed native write address was rejected by the existing span
     law before checking the new edit proof.

     A scratch proof lifts the support bound through a complete
     actual native grouped scan, assuming each input byte costs
     at most seven holes. The scheduler induction remains open.
     The scratch path is in
     `artifacts/codec/roof-prefix/current-stage-support.txt`.

119. Check hole support for the full grouped scan and its schedule.
     Every native read supplies a supported source slot and
     leaves the source array supported for the next read. The
     grouped scan threads the next-column support through each
     byte of each admitted group. Skipped groups, a saturated
     table and exhausted fuel preserve the same outcome cases.
     The public scan law uses production digit addition.

     For every prefix, every stage from the actual masks and
     column-option generator has byte costs at most seven.
     The schedule keeps the compact Boolean witness until an
     individual scan needs the per-byte proof. This lets the
     checker reuse the finite byte-domain proof without
     normalizing the whole list when building the schedule
     witness. Runtime source is unchanged. Both new entries, the
     proof index and both negative controls passed. The full run
     reached the 10-second CPU cap at the unchanged top-eight
     proof, and a suffix retry reached the same cap at the
     unchanged representative-class proof. A transitive import
     audit confirmed that the 119 earlier entries use identical
     sources to iteration 118, where they all passed.

     A separate scheduler proof now composes the actual scan from
     supplied per-stage byte bounds and passes the geometric
     bound to the final stage. Connecting it to the production
     prefix witness within the checker caps and identifying the
     numeric count remain open. Receipts are in
     `artifacts/codec/roof-prefix/`.

120. Carry the geometric bound through the actual prefix scheduler.
     The induction starts at the zero-hole seed. Each middle
     stage moves the common bound up by seven and deducts one
     stage from the remaining allowance. All byte bounds come
     from the actual masks and generator. Every final-stage proof
     receives the supported source layer and a bound of at most
     70 after its column. Empty schedules and both cutoff variants
     keep the executable fuel and peak sizes.

     Isolating the finite byte-domain proof lets the schedule
     reuse it without loading the upper-histogram proof. In an
     A/B/B/A comparison under the same checker caps, schedule CPU
     time dropped from 8.71 and 8.89 seconds to 1.81 seconds in
     both candidate runs. The scheduler support check now fits
     under the cap with the production prefix and length laws
     loaded together. The rebuilt merge fixture matches both
     reference receipts and the previous machine-code text section.
     All 123 ordinary entries, the proof index and both negative
     controls passed. The initial run reached the 10-second CPU cap
     at the existing cap selection proof. That entry and the suffix
     passed on retry under the same caps.

     Follow-up scratch laws prove that a successful native
     insertion adds exactly the incoming mass at its geometry key
     and hole/parity label, for any additive digit valuation.
     They use the real edit witness and an array-wide sum law.
     Numeric correspondence at the fixed radix and composition
     with the retained codec remain open. The scratch location
     is recorded in
     `artifacts/codec/roof-prefix/current-stage-support.txt`.

121. Verify the coefficient total of each native hash insertion.
     The array law lifts the exact change at a selected leaf to
     the total across the whole table. The insertion theorem uses
     the old and new slot from the native probe and applies that
     law to any geometry key and any hole/parity label. A
     successful insertion adds precisely the matching incoming
     coefficient. Probe and capacity cutoffs keep their existing
     outcome. A shared valuation now defines the counts used in
     both the spectrum merge and terminal emission proofs.
     A mutation that credited the wrong geometry key was rejected
     by the insertion proof. All 125 ordinary entries, the proof
     index and both negative controls passed. The suite resumed
     from the emission proof after correcting a type annotation.
     Runtime source is unchanged.

     The scratch arithmetic check verifies the fixed 2^37 radix
     when the statement and proof use the same factored expression.
     Comparing that expression with the existing radix or addition
     aliases still hits the checker stack limit. The transaction
     law is reusable with any additive coefficient operation.
     Actual grouped-scan count composition remains open.

122. Verify exact arithmetic at the factored radix and one native advance.
     The digit law checks natural-value addition at the product
     of two positive factors. Its explicit 2^37 specialization
     checks without expanding the result as a unary natural.
     Applying this law through the existing addition wrapper
     or through a larger template still hits the checker stack
     limit. That makes the scalar result a usable reference
     for a later specialization, with the production bridge
     still open.

     An intermediate native advance now has a count law. It
     shifts the actual incoming hole labels, flips parity when
     required, applies the cap, computes the projected key, and
     adds exactly the resulting coefficient there. An empty
     shifted spectrum adds zero. The proof covers the actual
     starting address and the collision probes. Fresh layers
     have zero total at each label. The seeded layer
     contributes the initial spectrum through one real array
     write. The grouped scan and terminal accumulation still
     need to compose these deltas.

     The full explicit-radix spectrum merge checks at the fixed
     radix when the factors are passed as ordinary data. The
     public law covers every hole/parity label and arbitrary
     input spectra. This avoids substituting the large natural
     into a proof template. The default runtime wrappers still
     need the corresponding proof.

     Moving key equality into the insertion proof removed the
     advance law's dependency on the upper-histogram proofs.
     The advance check used 6.42 CPU seconds after two attempts
     at the previous dependency layout hit the 10-second cap.
     All 128 ordinary entries, the proof index and both negative
     controls passed. The original suite stopped at its aggregate
     example under the CPU cap. The example passed in isolation,
     and the eleven entries affected by the final edits passed
     under the original caps. Runtime source is unchanged.

123. Compose exact additions through a native intermediate scan.
     The actual byte loop threads the observed layer total
     through each successful insertion. Every admitted group
     therefore contributes the sum for its original bytes.
     When a group is blocked, it charges fuel and adds zero.
     Neither fuel exhaustion nor a full destination supplies
     evidence of a completed count. The theorem holds for
     every geometry key and hole/parity label with additive
     coefficient arithmetic. The entry checked in 6.35 CPU
     seconds under the existing cap.

     The ungrouped reference law counts one guarded contribution
     per original byte, even when several bytes share a geometry
     representative. A second induction follows the actual span
     reads and adds precisely the sum of each visited slot's
     contributions. An open slot and an empty span add zero.
     Terminal transfers and the whole-scheduler count
     correspondence remain to be composed. All 131 ordinary
     entries, the proof index and both negative controls passed.
     The unchanged roof-board entry reached the CPU cap, and
     it passed when the suite resumed under the same caps.

124. Verify exact totals through the full terminal scan.
     The native terminal runner now supplies digit addition
     explicitly to its existing emitter. This lets the proof
     verify histogram depth without expanding the fixed
     radix. The final native scan adds the exact guarded sum
     for each reserved bin. The proof follows both the
     grouped original-byte loops and all source-span reads.
     It uses the actual per-slot hole support and acquires
     each exact physical read from its hole/parity label.
     A fresh terminal histogram has the designated zero digit
     at every address. A rejected gate adds zero, and a
     mutation depositing through that gate failed the count law.

     The three new entries checked in 6.13–6.97 CPU seconds.
     Across the split suite, 131 of 134 entries passed, including
     every entry whose imports changed. The proof index and both
     negative controls passed. `CodecRoofTop`, `CodecRoofClass`
     and `CodecCapRank` reached the 10-second CPU limit on retry.
     Their source and transitive imports are byte-identical to
     stage 123, where all three passed.

     The native fixture match covers default output and the
     six-fixed-column receipt, including count, work and peak
     sizes. In A/B/B/A comparisons, the previous build used
     1.53–1.55 seconds of user CPU and the new build used
     1.54 seconds on both runs. Peak RSS was 274,546,688 bytes
     in every run. The binary text changed and the integrated
     build matches the tested candidate's text.

     The count laws use an additive valuation for the default
     digit operation as a premise. The arithmetic witness and
     correspondence between the staged sums and the reference
     word count are the next dependencies.

125. Preserve raw geometry checks through column representatives.
     The mapped cursor starts at the same zero window and
     commutes with every raw byte transition. It retains the raw
     row observations, hole charges and parity. The single-shape
     class proof lifts to every compiled interior check and all
     three right-wall checks at the production shift bound.
     Replacing a byte's representative by the zero column fails
     the transition law.

     The shift bound is now passed through the representative
     predicate. This avoids expanding 33 shifts for every
     canonical lane during proof conversion. In A/B/B/A checks,
     both baseline class proofs reached the 10-second CPU cap.
     The new class proof checked in 4.10 and 4.05 user CPU seconds.
     The native fixtures reproduced the default output and the
     six-fixed-column count, work and peak sizes. In eight
     interleaved runs the baseline used 1.56–1.57 user CPU seconds
     and the final candidate used 1.54–1.58. Candidate peak RSS
     rose by 16 KiB.

     The 135-entry suite passed 132 entries, the proof index and
     both negative controls. The roof-board, roof-top and cap-select
     entries reached the CPU cap again on isolated retry. Each has
     the same source and transitive imports as its previous pass.
     All affected entries passed.

     These equalities connect placement and terminal decisions.
     Composing the source-layer coefficients with the raw-word
     recurrence and proving native digit additivity remain open.

126. Express a shifted roof coefficient by its exact prior label.
     A destination bucket above the hole cap or below the byte
     charge receives zero. Otherwise its contribution is exactly
     the source bucket at the remaining holes and XOR-adjusted
     parity. The Bend proof follows the actual sparse shift for
     any valuation of the digits, including spectra with repeated
     labels. A scratch mutation that skipped the source parity
     reversal failed this law. This supplies the per-byte
     coefficient for the pending whole-layer recurrence.
     The new entry, the full proof index and both negative controls
     passed through `make test ENTRIES=Proofs/CodecRoofShiftPreimage.bend`.
     The other 135 entries have the same import closures as stage 125.

127. Prove the native raw histogram's count of accepted words.
     An observed bin of a perfect histogram receives a deposit
     exactly when the masked indices agree. For two in-range
     addresses this is ordinary index equality. The raw count
     theorem follows the native array through each admitted and
     rejected branch and preserves its depth. The observed bin
     gains precisely the scalar recurrence's total, with the
     initial value carried through arbitrary prefilled arrays.
     From a fresh allocation the initial value is zero.
     Dropping the remaining choices from the recurrence failed
     the proof in a scratch mutation.

     Both new entries, the proof index and both negative controls
     passed through the focused `make test` run in 3.86 user CPU
     seconds. Existing check entry imports are unchanged. The
     native merge scheduler still needs correspondence to the
     word recurrence.

128. Count the same accepted words in forward column layers.
     Each raw byte contributes one successor when its placement
     gate allows it and its cumulative hole count fits. The proof
     preserves the number of accepted continuations in one
     forward step, then composes the steps through every stage.
     An over-cap cursor contributes zero because each later
     charge is nonnegative and the terminal gate requires the cap.
     The resulting forward terminal sum equals the observed
     bin of the actual raw histogram started from the initial
     cursor. Different paths remain separate contributions.

     The new entry, the proof index and both negative controls
     passed in 2.28 user CPU seconds through the focused
     `make test` run. Reversing the hole check failed the
     forward step proof in scratch.

129. Transfer the forward count through the compiled representatives.
     The proof uses a reusable witness for each actual compiled
     interior check. Mapping a raw forward layer yields exactly
     the next representative layer, with its byte order and
     multiplicity. A representative changes geometry while
     preserving the hole and parity address and the decision
     made by the terminal check. The direct native histogram
     therefore agrees with the representative forward terminal
     sum at every observed address. The prefix specialization
     checks the production masks, piece catalog and 33 shifts.
     Replacing a representative by the physical column in the
     mapped recurrence failed the transition proof in scratch.

     All 140 entries, the proof index and both negative controls
     passed. The roof-board and roof-top checks reached the CPU
     cap in the suite and passed on isolated retry with the same
     limits. The final focused suite, including the prefix
     specialization, used 7.27 user CPU seconds.

     The next dependency is to carry these multiplicities
     through the weighted hash layers and terminal deposits.
     Scratch checks in `../artifacts/codec/roof-prefix/` show
     that arbitrary per-label weighted sums can be pulled back
     through the actual shift and added through the sparse merge
     under the existing arithmetic premise. The directory is
     recorded in `current-roof-observation-shift.txt`.

130. Verify additive observations through a complete native layer.
     A sparse bin fold now handles both per-label counts and
     arbitrary label-weighted sums. A capped shift evaluates the
     score at the shifted holes and parity. The sparse merge
     adds the observations when the digit arithmetic is additive.
     The shared table proof checks the fresh and seeded allocations,
     each successful insert and byte transfer, and every completed
     grouped scan across its source span. Old per-bucket proofs
     reuse the same argument. Changing the parity of a weighted
     term or dropping the remaining original bytes rejected the
     corresponding proof in scratch.

     In paired A/B/B/A checks of `CodecRoofSpanMass`, the new
     proof took 6.05–6.09 user CPU seconds and used 558–565 MiB
     peak RSS. The baseline took 6.47–6.64 seconds and used
     597–615 MiB. These timings cover proof checking.
     All 142 entries, the proof index and both negative controls
     passed. The aggregate example reached the CPU limit once
     and passed its retry with the same limit. The final
     weighted arithmetic entry also passed after reusing the
     common multiplication law.

131. Use continuation scores on the actual native intermediate scan.
     A completed scan into a fresh layer preserves the exact weighted
     sum over its source span, using any score by geometry key,
     holes and parity. A byte's contribution is computed from its
     source spectrum using the score at the actual successor key
     and shifted label. The same observation gives the score of
     one empty word at the native seed when zero and one have
     their usual digit values. At a terminal key, the indicator
     for a hole and parity label gives exactly the coefficient
     admitted by the histogram's terminal predicate.
     Selecting the opposite terminal parity failed the proof
     in a scratch mutation. The new entry, the proof index and
     both negative controls passed in 8.16 user CPU seconds
     through the focused `make test` run. The other 142
     entries retain the import closures from step 130.

     The scheduler proof still needs to connect the source-span
     sum to the whole-layer observation at the pulled-back score
     and compose it with the representative recurrence. Production
     digit addition still needs its arithmetic witness.

132. Express a byte's pullback as a score on the source bins.
     The shift law now checks the same weighted fold on both sides.
     Before the byte, the score reads the destination at the increased
     hole count and shifted parity, with a zero above the cap. The
     score-addition law proves that adding two continuation scores
     adds their weighted totals. The next step is to fold those
     scores over the admitted bytes of an intermediate scan.
     Deliberately reversing the parity mapping and doubling the first
     score each caused its corresponding proof to fail. All 143
     entries passed across the split suite, along with the proof index
     and both negative controls. The unchanged aggregate example
     reached the 10-CPU-second limit with concurrent JIT disabled
     and passed with the default JIT setting at the same limit.

     A native performance pass tested delaying the parity swap until
     a bin passed the cap. In paired A/B/B/A runs, the baseline and
     candidate returned identical default, six-column and five-column
     reports. The six-column prefix took 1.50–1.51 user CPU seconds
     on baseline and 1.49–1.51 on the candidate, with about 262 MiB
     peak RSS for both. The five-column prefix took 3.20–3.23
     seconds on baseline and 3.19–3.20 on the candidate, with about
     50 MiB on both. Retired instructions changed by less than 0.1%
     on each workload. The full-root baseline reached the fixed
     25-CPU-second benchmark budget before producing a report.
     The candidate was dropped. Raw measurements are under the
     directory named by `../artifacts/codec/roof-prefix/current-shift-guard-bench.txt`.

133. Connect native address order to whole-table sums.
     On a perfect native array through depth 31, every in-range
     numeric read observes the element at the same position in
     the list view. The weighted sum of that list equals the
     recursive whole-table sum for every array shape and scoring
     function. The array laws are proof-only. A deliberate one-slot
     offset was rejected. The new entry, proof index and both negative
     controls passed. The remaining span proof must compose these laws
     over the visited positions and open slots outside the span.

134. Verify the weighted source-span sum against the whole table.
     The list view covers exactly the table capacity and carries the
     native read witness for every slot. With a valid span and open
     slots outside it, the native weighted sum equals the full table
     observed by that stage's slot contribution. The proof covers an
     empty span, either end of a nonempty span, and both padding ranges.
     All three affected check entries, the index, and both negative
     controls passed. A scratch proof with one extra interior position
     failed. The other 143 entries retained their prior import closures.
     The remaining stage proof must express each slot's contribution
     with the combined continuation score for the admitted bytes, then
     compose the stages with the representative recurrence.

135. Combine byte continuations into one score per source label.
     The grouped observation equals the guarded sum over the original
     byte list for any representative selector. The score for an admitted
     byte reads the successor key and its shifted hole and parity label,
     within the cap. A blocked byte contributes zero. The grouped slot
     contribution equals one weighted observation of the source spectrum
     using the sum of those scores. The next proof must lift this slot
     equation to the full layer and compose it with the schedule.

     The representative selector is abstract during the proof, and the
     byte proof has its own entry, so the grouped check fits the existing
     CPU limit. In paired A/B/B/A runs the shared fold checked in
     6.93–7.34 user CPU seconds with 542–597 MiB peak RSS. The direct
     recursion checked in 8.15–8.26 seconds with 528–626 MiB peak RSS.
     Both checked the same law. The shared fold is retained, with
     benchmark logs named by `../artifacts/codec/roof-prefix/current-stage-score-check-perf.txt`.
     All five affected entries, the index and both negative controls
     passed. The checker rejected a scratch version that ignores the
     geometry gate. The other 143 entries retained their import closures.

136. Verify one complete backward recurrence step on a native layer.
     The sum over the native table agrees with the combined score
     at each source key and label. From a certified source layer,
     a completed native intermediate scan into a fresh destination
     gives exactly that pulled-back observation under an additive
     digit valuation. Sharing the span observation definitions lets
     the whole-source proof check without loading the scan proof.
     The completed-stage entry checked in 7.84 user CPU seconds.
     All 16 affected entries, the index and both negative controls
     passed. The checker rejected a source parity reversal. The
     other 134 entries retained their prior import closures.
     Next, connect the terminal histogram to the same recurrence
     and compose the stages with the reference word count.

137. Verify the last column with the same backward recurrence.
     The terminal and intermediate proofs now share the weighted byte,
     choice and span observations. The terminal indicator selects the
     native coefficient after the actual geometry gate, hole charge
     and parity shift. The completed final scan adds the certified
     source layer's pulled-back observation to the requested histogram
     bin. The law takes an additive digit valuation and the existing
     label, geometry and source-span witnesses. The completed terminal
     entry checked in 6.94 user CPU seconds. All eight affected entries,
     the proof index and both negative controls passed. The checker
     rejected a scratch version selecting the opposite parity.
     The other 144 entries retained their prior import closures.
     The next proof carries the selected bin through sparse term
     extraction and composes the whole schedule from the native seed.

138. Verify the selected bin in the actual returned sparse spectrum.
     Looking up a reserved hole/parity label after the native finisher
     gives the same digit as reading that position in its source
     histogram. Omitted zero bins recover zero. The one-column native
     scheduler now returns the preceding continuation count at every
     reserved label whenever it closes, under the checked geometry,
     capacity and additive digit premises. This is the base case for
     composing the full schedule. The completed terminal entry checked
     in 8.13 user CPU seconds with the new result included. All four
     affected entries, the proof index and both negative controls passed.
     The checker rejected a scratch lookup that returns one for an
     omitted bin. The other 149 entries retained their import closures.

139. Compose the full native upper schedule from its actual seed.
     The backward score applies each column to the continuation for
     its suffix. The production scheduler preserves the table and
     geometric support witnesses and yields that score at every
     reserved label it returns on completion. The proof starts at the
     actual one-history seed and uses the prefix's real column masks.
     It takes additive witnesses for both intermediate digit merging
     and terminal deposits. Identifying those wrappers directly causes
     a checker stack overflow when it expands the radix. The proof
     states each premise on the exact operation used. The shared
     schedule budget reuses the same seven-hole bound throughout.
     The new scheduler entry checked in 8.19 user CPU seconds.
     All five affected entries, the proof index and both negative
     controls passed. A scratch score that dropped the suffix was
     rejected. The other 150 entries retained their prior import
     closures. The comparison with the representative word count and the
     native arithmetic witnesses remain open.


140. Prove equality of backward and forward counts for an exact label.
     Share the forward enumeration across the raw, representative and
     backward comparisons so all three use the same cap and placement
     checks. Bend verifies that projecting a cursor to its geometry key
     preserves each admitted byte's contribution when its hole and
     parity labels are carried separately. Induction over the remaining
     columns equates the backward score with the forward terminal sum.
     The proof keeps the column mode abstract. Fully specializing the
     production selector exposed a Bend staging error in the existing
     recursion, which passes a runtime suffix through a compile-time
     score parameter. Connecting the terminal sum to the production
     histogram read remains open.

     All three affected entries, the proof index and both standard
     negative controls passed. The checker also rejected a flipped
     parity mutation. The other 153 entries kept their prior import
     closures. The new proof used 9.07 user and 0.64 system CPU seconds
     with 1,368,293,376 bytes peak RSS in an isolated check. Dropping
     the backing proof imports left unimplemented laws, so the imports
     were retained. The native runtime source has no changes in this
     step. Independent kernel verification was skipped.


141. Check the production selector and separate parity from histogram proofs.
     The direct backward count recurses on the remaining schedule and
     current choices. Its column mode is ordinary data, so the forward
     proof covers the production 33-shift selector without a second
     specialization of the proof. A separate induction equates the
     direct and folded scores for all schedules under a pointwise
     selector witness. The actual native representative supplies that
     witness. Feeding the direct recursion into the scheduler proof
     exceeded the checker budget during development, so the scheduler
     retains the original weighted fold and uses a separate agreement
     law for composition.

     Extracting the two shared parity identities and the pure terminal
     score removed the histogram proofs from the forward entry's
     imports. The forward specialization alone took about 0.7 CPU
     seconds before adding the explicit selector-agreement check.
     Final checks in A/B/B/A order at the existing limits took 9.73
     and 9.25 CPU seconds for the previous entry and 3.78 and 3.92
     seconds for the new entry, including runner overhead. Peak RSS
     fell from 1,377–1,398 MB to 299–303 MB. These timings measure
     proof checking. The final logs are
     `../artifacts/codec/roof-prefix/backward-final-pair-*.log`.

     All eleven affected entries, the proof index and both standard
     negative controls passed. Replacing the chosen representative
     with the physical column failed both the forward and backward
     agreement proofs. The other 146 entries kept their prior
     import closures. Independent kernel verification was skipped.
     The completed native spectrum still needs the score equality
     transported through its result, and the reference histogram
     still needs the exact-label read.


142. Read the production reference histogram by exact hole/parity label.
     A bounded frontier gains at most seven holes per scheduled
     column, so each final cursor uses at most 70 holes even at a
     larger configured cap. The terminal gate and geometry bound
     put each accepted cursor's native address inside the allocation.
     Two in-range addresses agree after masking exactly when their
     numeric slots agree. The shared bucket law identifies that
     comparison with both label fields. At the native allocation
     depth, the raw histogram for every prefix therefore reads the
     direct representative backward count at each reserved label.

     The upper bucket proof now derives its arithmetic directly
     from small parity and address lemmas. Paired A/B/B/A checks
     took 9.90 and 9.73
     CPU seconds before and 1.68 and 1.95 seconds after. Peak RSS
     fell from 1,326–1,409 MB to 234–245 MB. The explicit native
     selector equality has its own entry so the reference proof can
     use the direct selector without checking that equality again.
     Logs are `../artifacts/codec/roof-prefix/upper-bucket-pair-*.log`.

     All 25 affected entries, the proof index and both standard
     negative controls passed. The checker also rejected a read
     that encoded the opposite parity. The other 136 entries kept
     their import closures. Independent kernel verification was
     skipped. Transporting the completed native spectrum through
     this count and discharging its digit arithmetic premises
     remain open.


143. Use a single direct count for the native scheduler and reference.
     The scheduler's column recurrence now pulls each weighted
     coefficient back to the direct successor count. It uses the
     original byte selector throughout. The same callback appears
     on both sides of the column proof, so the scheduler can check
     with its concrete merge key and compiled frontier plan. Every
     completed native spectrum returns that count at each reserved
     label under the additive and seed valuation premises.

     A separate induction aligns the fixed callback with the
     reference counter's runtime column mode. The reference
     histogram law transports its exact read to the native count
     using the separately checked production selector equality.
     The concrete scheduler entry took 8.49 CPU seconds and the
     reference transport took 6.54 CPU seconds in isolated checks.
     Inlining the selector witness and composing both complete
     proof closures exceeded the checker limit. The minimal
     native radix and digit-operation alias checks also exhausted
     the machine stack. Those experiments leave the digit wrapper
     premises and the combined check open.

     All eight affected entries, the proof index and both standard
     negative controls passed. The direct selector proof rejected
     a fixed callback replaced by physical column selection. The
     other 157 entries kept their import closures. Independent
     kernel verification was skipped.


144. Carry equal upper spectra through the native lower-band sum.
     The native weight lookup preserves the coefficient cache and
     equals the eligible lower-cell total under its digit deposit
     premise. The production summation now selects a single
     multiply-accumulate callback for one shared fold. A checked
     specialization proves the dot-product identity for the actual
     entry point under the deposit and accumulator premises.
     Equal valued coefficients at each paired label yield equal
     results through that entry point, including omitted zeros.

     The explicit factored digit operation still checks. Using the
     fixed radix directly in the native terminal callback, exposing
     its successor, and delaying its construction until after the
     digit cases each still triggered stack overflow in the broader
     checks. These trials were isolated. The proof of the default
     wrappers and the reference histogram's natural-to-digit
     readout remain open.

     A/B/B/A native replays gave byte-identical output for the
     brute-force lower cases and the merged-prefix fixtures. The
     lower fixture took 0.31–0.32 CPU seconds before and 0.31–0.33
     after, with 2.79 MB peak RSS in all four runs. The merge
     fixture took 0.20–0.21 CPU seconds on each side, with about
     19.1 MB peak RSS. The paired CPU ranges overlap for both
     fixtures. The receipt directory is recorded in
     `../artifacts/codec/roof-prefix/lower-band-replay-dir.txt`.


     All 76 affected entries, the proof index and both standard
     negative controls passed. The checker rejected a mutated dot
     product that read the next occupied-cell residue. The other
     91 entries kept their import closures. Independent kernel
     verification was skipped.


145. Verify the ordered readout of the reference histogram.
     The reference reader skips zero natural bins, decodes each
     positive bin as a hole count and parity, and passes the exact
     original natural count to the supplied digit conversion. The
     paired proof derives the reserved length from the configured
     cap and preserves the reverse slot order. A separate law
     constructs the exact readout view from any affine histogram.
     Checking the whole law with the default radix conversion still
     overflows the pinned checker stack. The symbolic readout checks
     without expanding that radix.

     The reference reader now computes quotient and remainder together.
     The native eight- and nine-column fixtures gave byte-identical
     before/after outputs. Four trials per build of one million
     142-slot synthetic readouts also matched. Baseline CPU time was
     1.00–1.04 seconds and candidate CPU time was 1.00–1.01 seconds.
     Retired instruction counts differed by less than 0.03%, with peak
     RSS near 1.6 MB on both builds. The optional brute-force direct
     fixture hit the 10-second
     CPU cap on the baseline. Receipts are recorded in
     `../artifacts/codec/roof-prefix/reference-terms-replay-dir.txt`.

     A separate scratch prototype bypassed byte enumeration when the
     masks fixed all eight bits. A native check matched the full
     ordered byte lists for all 65,536 eight-bit mask pairs. The
     setup-only fixture with nine known columns used about 66.5%
     fewer instructions at the same peak RSS. The 2,000 repeated
     nine-column counts used about 1% fewer instructions, and the
     eight-column count took 0.11 CPU seconds across both builds.
     This candidate stays in the receipt directory pending a proof
     of equivalence for the production interface.

     All 74 affected entries, the proof index and both standard negative
     controls passed. The other 94 entries kept their import closures.
     A scratch mutation of the slot divisor failed the hole/parity
     proof. Independent kernel verification was skipped.



146. Connect the paired histogram readouts to the native lower fold.
     Under an exact positive-count lift, the reference terms have
     the natural weighted total of their original bins. The native
     lower fold preserves its cache and adds this total to the
     initial value under its existing arithmetic premises. If all
     reserved sparse lookups equal the reference counts, the native
     digit and natural histogram readouts give identical valued
     results. The readout comparison permits zero suppression.

     A separate scheduler induction checks that every completed
     scan consists of exactly the paired terms of its terminal
     histogram. Intermediate continuations preserve this shape in
     the completed result. Cutoff results carry no counted total.
     The prefix-specific transport and default digit arithmetic
     remain obligations.

     All three new check entries, the proof index and both standard
     negative controls passed. The existing 168 import closures are
     unchanged. Scratch mutations that read the even amount for an
     odd reference bin and finish a terminal scan with a zero hole
     cap each failed the intended proof. Production source did not
     change. Independent kernel verification was skipped.



147. Connect the weighted comparison to the production prefix and receipt.
     The compiled reference histogram and native prefix scan now
     share the same definitions across proof entries. The weighted
     comparison transports every reserved label through its actual
     native closure and raw histogram read using their common
     continuation count. The receipt law checks that a completed
     scan reports the same weighted value as the reference readout.
     Cutoffs report Deferred, and both paths preserve work spent
     and peak sizes.

     The existing per-label native and reference proofs each
     supplied the required input callback in separate scratch
     checks. They took 8.83 and 6.67 CPU seconds with peak RSS of
     about 818 MB and 481 MB, respectively. The trial importing both
     bodies into the weighted comparison exceeded the 10-second CPU
     cap. The checked source keeps them as explicit proof inputs.
     The default lift and fold arithmetic still need to be
     discharged. Logs are recorded in
     `../artifacts/codec/roof-prefix/prefix-closure-dir.txt`.

     All four affected entries, the proof index and both standard
     negative controls passed. The other 168 entries retain their
     import closures. The checker rejected a changed cap at the
     reference readout and an Exact receipt substituted for a cutoff.
     Production source did not change. Independent kernel
     verification was skipped.



148. Stop scaling a limb once its remaining quotient is zero.
     The native multiplier skips the remaining splits, upper scale,
     and addition at that point. The existing product proof now
     covers that branch. The fixed-radix proof specializes the
     factored product as a whole function of both operands. Checking
     a separately written concrete equality for the default product
     wrapper still overflows the pinned checker stack.

     The A/B/B/A multiplication fixture matched its output on
     4,000,000 mixed single- and double-limb products per run.
     The candidate retired about 14.3% fewer instructions and took
     0.97 CPU seconds versus 1.05–1.06 before. Peak RSS was about
     1.6 MB on both builds. The lower-band and merged-prefix fixtures
     matched byte for byte, with overlapping CPU times and peak
     RSS within 16 KiB. The replay directory is recorded in
     `../artifacts/codec/roof-prefix/product-replay-dir.txt`.

     The native boundary fixture matched every limb of 121 products,
     including maximum limbs and both sides of split thresholds.
     All 81 affected entries, the proof index and both standard
     negative controls passed. The other 91 entries keep their import
     closures. A scratch mutation that dropped the last nonzero chunk
     failed the value proof. In one paired check of the product entry,
     CPU time was 7.58 seconds before and 7.00 after, with peak RSS
     of 667 MB and 551 MB, respectively.

     Isolated factorized proofs also checked the reference lift and
     multiply-and-add step at the fixed factors. Applying the lift
     proof directly to the default wrapper exceeded the checker stack.
     Independent kernel verification was skipped.



149. Verify the explicit arithmetic operations of the native roof fold.
     The lower coefficient scan carries the two radix factors into
     its guarded deposit. The weighted fold calls the factored
     multiply-and-add directly. The first product becomes the
     accumulator without an addition. The reference lifts a
     natural count using the same explicit radix. The existing
     proof entries now check those operations for symbolic factors
     and at the production radix, and the weighted proof files
     share the same premise types.

     The fully specialized receipt trial still exceeded the
     checker stack. A diagnostic copy of the compiler traced this
     to type conversion in weak normalization. The committed
     checks use the unchanged pinned compiler. The trial and trace
     are in the directory recorded by
     `../artifacts/codec/roof-prefix/fixed-operations-dir.txt`.

     The A/B/B/A lower-band, eight-column reference and merged
     prefix fixtures gave byte-identical output. CPU time ranges
     overlapped, peak RSS differed by at most 16 KiB, and instruction
     counts differed by less than 0.1% in each fixture. All 85
     affected entries, the proof index and both standard negative
     controls passed. The other 87 entries retain their import
     closures. The checker rejected scratch mutations that dropped
     the first product and changed the result of a rejected deposit.
     Independent kernel verification was skipped.



150. Verify one native lower coefficient layer as a convolution.
     The production scatter shares its loop with the generic proof
     version. Under the digit add and scale equations, the entire
     scatter adds the weighted choices at an observed slot and keeps
     the table depth. The layer law reads the actual source array and
     sums the contributions of all scanned coefficients, including
     the zero bins the implementation skips.

     In-range writes and destinations give the ordinary natural
     cell-index convolution. Zero-valued sources need no write
     bound. The actual physical row factor fits when the previous
     support bound plus the row width fits. The remaining sweep
     proof must establish this support from its seed through every
     row and match the coefficients to physical assignments.

     All 86 affected entries, the proof index and both standard
     negative controls passed. The other 89 entries retain their
     import closures. The checker rejected a one-cell write offset
     and a source scan that advanced by two slots. Independent
     kernel verification was skipped.

     A/B/B/A native lower-band and merged-prefix fixtures matched
     byte for byte. CPU time ranges overlapped, and peak RSS was
     identical within each fixture. The receipts are recorded in
     `../artifacts/codec/roof-prefix/lower-layer-replay-dir.txt`.



151. Carry the lower coefficient support through the seeded sweep.
     The native seed reads as one at index zero and zero in every
     other logical slot. Each fresh row computes the logical
     convolution, and every term is zero at or above the prior
     support bound plus the row width. The sweep preserves that
     support and the table depth through every row. The production
     12-by-10 specialization has 121 logical slots and a support
     bound of 120. The proof retains the digit add and scale equations,
     and it leaves the physical assignment count as a separate
     obligation.

     All three affected entries, the proof index and both negative
     controls passed. The other 174 entries retain their import
     closures. A timed full sweep entry used 2.78 CPU seconds and
     361 MB peak RSS. The checker rejected shifting the native seed
     by one slot and allocating the wrong depth for each row
     destination. Native source did not change. Independent kernel
     verification was skipped.


152. Identify every native lower coefficient with the row polynomial.
     The natural-number model starts with the empty band and multiplies
     by each row factor. Its binomial factors agree with the native
     factors, and the equality applies to every logical coefficient read.
     The proof keeps the digit arithmetic and address bounds explicit.
     Assembling the physical prefix row masks and transporting the count
     through the weighted lookup and upper traversal remain open.

     Moving the binomial proof out of the geometry entry brought one
     timed combined check from 9.65 to 3.03 CPU seconds, with 378 MB
     peak RSS on the final check. The runtime codec source was unchanged.
     All five affected entries, the proof index and both negative
     controls passed. Shifting the model coefficients by one slot was
     rejected at the row agreement proof. The other 174 entries retain
     their import closures. Independent kernel verification was skipped.


153. Carry the lower row polynomial through the native weighted join.
     An accepted native cache build returns the lower table used by the
     proof. Every selected cell index lies within its coefficient range.
     The native dot product uses exactly the lower polynomial weights
     for the supplied upper counts and preserves the cache. Completed
     merge receipts carry that value. Cutoffs stay deferred and both
     outcomes retain their work and peak counters. The 12-by-10 join
     discharges the address bounds. Digit equations and physical board
     assembly remain open.

     The new entry used 3.22 CPU seconds and 401 MB peak RSS, with
     the production specialization retaining the shared area expression
     to avoid expanding the full sweep during type checking. The
     focused entry, full proof index and both standard negative controls
     passed. Shifting the first polynomial coefficient used by the sum
     or reporting a cutoff as exact was rejected. The other 179 entries
     retain their sources and imports. Independent kernel verification
     and runtime benchmarks were skipped. Native runtime source was
     unchanged.


154. Interpret the polynomial using physically positioned row words.
     The word table enforces each forced occupied or vacant cell. Its
     count for a consistent row equals the corresponding binomial
     coefficient, and every accepted word has exactly the forced
     population plus the requested free-cell population. Giving empty
     and full rows zero weight yields the native factor. Replacing every
     factor by its physical histogram preserves the full lower
     polynomial and the actual weighted merge receipt under the
     arithmetic, address and mask-consistency premises.

     A version specialized directly to twelve rows hit the checker CPU
     cap. The generic composition checked in 3.10 CPU seconds with
     365 MB peak RSS. Both affected entries, the proof index and both
     standard negative controls passed. The checker rejected a forced
     occupied cell interpreted as vacant and a full row admitted by
     the physical histogram. The other 179 entries retain their
     sources and imports. Native runtime source was unchanged.
     Independent kernel verification and runtime benchmarks were skipped.


155. Count the explicit lower-board assemblies.
     The reference lists actual bit rows and assembles them into
     complete lower layouts. Each accepted word occurs once in its
     row table and each rejected word occurs zero times. The proof
     counts the Cartesian extensions in each occupied-cell bucket
     and equates the bucket length to the native merge's coefficient
     under the existing premises. Whole-layout membership and
     uniqueness against the reconstructed column-board predicate
     remain open.

     The new entry checked in 3.10 CPU seconds with 421 MB peak
     RSS. The focused check, proof index and standard negative
     controls passed. The checker rejected dropping a Cartesian
     branch and relabeling the occupied branch as vacant. A native
     2-by-2 example produced four layouts with free masks, two with
     a fixed row, and zero with conflicting masks at the two-cell
     population. The other 181 entries retain their sources and
     imports. Independent kernel verification was skipped.


156. Prove exact occurrences through one assembly step.
     A layout's occurrence count is the convolution of its own
     predecessor and row counts. Unique components can produce
     exactly one copy at their combined population. Missing
     components produce zero copies. Both results transfer to the
     actual next table. Direct bit inspection determines the unique
     admissible free-cell count, with a proof that it lies within
     the range emitted by the row generator. The next step derives
     the occurrence witnesses directly from the groups and carries
     them from the seed through every row.

     The focused entry checked in 3.25 CPU seconds with 437 MB
     peak RSS. The proof index and standard negative controls
     passed. The checker rejected ignoring the predecessor layout
     and treating a forced one as a freely chosen one. The other
     182 check entries have the same sources and imports.
     Independent kernel verification and runtime benchmarks were
     skipped.


157. Derive row occurrences from the actual groups and start the sweep.
     Physical inspection rejects contradictory masks and rows with
     zero or full occupancy. An eligible row has one occurrence in
     the complete group list, with its population as the group label.
     The exact next-bucket law now takes the inspected word directly.
     The empty seed contains one copy at zero and supplies the first
     step's predecessor. Propagating the predecessor occurrence
     across all remaining layers is still open.

     The new entry checked in 2.93 CPU seconds with 422 MB peak RSS.
     The focused check, proof index and standard negative controls
     passed. The checker rejected admitting full rows and dropping
     the predecessor population from the destination. The other
     183 entries retain their sources and imports. Independent kernel
     verification and runtime benchmarks were skipped.


158. Carry exact layout occurrences through the full lower sweep.
     Every typed sequence of positioned row words has exactly the
     predicted occurrence at each in-range bucket of the seeded
     sweep. A valid layout occurs once at its accumulated occupied
     total. A disallowed row or a total outside the table leaves no
     occurrence. The proof establishes the single-predecessor
     witness at every layer. The row-to-column correspondence and
     upper-band join still need board-level proofs.

     The focused check took 2.96 CPU seconds with 417 MB peak RSS.
     The proof index and standard negative controls passed. The
     checker rejected resetting the accumulated occupied-cell count
     and preserving a population beyond the last slot. A native
     3-by-3 fixture returned one occurrence at the correct total and
     zero for the wrong total, insufficient capacity and a forbidden
     cell. The other 184 entries retain their sources and imports.
     Independent kernel verification was skipped.


159. Connect the full lower sweep to native column masks.
     Rectangular transposition preserves every swapped coordinate
     and is its own inverse. Reading and reconstructing native U32
     columns preserves the lower cells. The dimensioned sweep
     recipe and its top-first rectangular grid round-trip both ways.
     Native row reads use the same lower cells at decreasing
     physical indices, and the exact occurrence law applies to those
     reads. The combined native column predicate and the upper
     partition remain to be checked.

     Both new entries, the proof index and the standard negative
     controls passed. The combined native row entry took 3.04 CPU
     seconds with 397 MB peak RSS. The checker rejected inverting a
     transposed bit and shifting the native row read. A native
     3-by-4 fixture produced the expected top-first rows and
     reconstructed columns with the bit above the cut cleared.
     The other 185 entries retain their sources and imports.
     Independent kernel verification was skipped.


160. Check native lower eligibility and the complete prefix mask split.
     With the native column and mask widths matched, row inspection
     accepts exactly the native row bits that satisfy the prefix
     masks and have strictly intermediate occupancy. It returns
     the exact direct population. The full sweep uses this native
     predicate in its exact occurrence law. The prefix observed on
     the original columns is the conjunction of the lower mask
     gate and the shifted upper mask gate. The complete upper
     partition and joint budgets still require proofs.

     The new entry checked in 4.18 CPU seconds with 488 MB peak RSS.
     The focused check, proof index and standard negative controls
     passed. The checker rejected admitting a full row, ignoring a
     forbidden bit and shifting the upper split. A native 3-by-3
     fixture counted three occupied cells and rejected a forbidden
     bit, a full row, an empty row and insufficient capacity.
     The other 187 entries retain their sources and imports.
     Independent kernel verification was skipped.


161. Apply the whole-board hole and parity budget to the native receipt.
     The lower segment equals a full population scan filtered by
     the combined budget. Lower and upper hole charges add to the
     difference between total hull area and total occupancy. Storing
     upper parity is sufficient for the width-ten gate. For a supplied
     upper spectrum, a completed native receipt gives the weighted
     count of lower assemblies that satisfy the combined budget,
     under the existing arithmetic, address and mask premises.

     Pulling the budget lemmas out of wide-digit arithmetic and
     reusing the small parity proof reduced the same A/B/B/A budget
     check from 9.57–10.01 to 2.75–2.94 CPU seconds. Peak RSS
     went from 646–739 MB to 354–393 MB. The final receipt entry
     took 3.26 CPU seconds and 387 MB peak RSS. All four affected
     checks, the proof index and standard negative controls passed.
     The checker rejected a budget that ignored upper holes. A
     small native fixture gave identical segmented and full weights
     at both tested parities and for an exhausted hole budget.
     The other 186 entries retain their sources and imports.
     Independent kernel verification was skipped.


162. Interpret raw upper histogram counts as lists of physical words.
     The prefix-derived raw histogram records exactly the length
     of the corresponding explicit list of column masks. Exact
     option membership rules out duplicates within a single
     column. Every byte in the native 240-code domain carries
     the correct physical population and hole charge, and folding
     accurate bytes gives the cursor's physical hole total and
     occupancy parity. Full-word occurrence and the physical label
     test for each listed word remain to be composed.

     The upper-word entry checked in 1.98 CPU seconds with 251 MB
     peak RSS. The options and label entry checked in 2.42 CPU
     seconds with 285 MB peak RSS. Both affected checks, the proof
     index and standard negative controls passed. The checker
     rejected an above-range byte, a blocked branch and an extra
     hole charge. A native three-column fixture matched both
     nonempty histogram buckets and an empty bucket. It also
     confirmed option membership at the minimum, a masked-out
     code and the first code above the range. The other 190
     entries retain their sources and imports. Independent kernel
     verification was skipped.


163. Prove exact upper-word occurrences by single-path replay.
     The reference words now store raw bytes in stage order. Their
     per-layout occurrence count equals the traversal restricted to
     those bytes, and the native options supply at most one match for
     every position. The prefix list has one copy exactly when replay
     reaches its observed bucket. The comparison law identifies exact
     U32 words. Applying the physical hole/parity label theorem to a
     successful replay remains open.

     The membership entry checked in 2.97 CPU seconds with 308 MB
     peak RSS. Both affected entries, the proof index and standard
     negative controls passed. The checker rejected ignoring a
     leading byte and accepting an empty target with stages left.
     A native three-column fixture agreed for two matching routes,
     a wrong bucket, a reordered word and two short words. The other
     191 entries retain their sources and imports. Independent kernel
     verification was skipped.


164. Classify the unique upper replay by physical hole count and parity.
     The terminal cursor carries the hole count and occupancy parity
     computed from the layout's literal bytes and stays within the
     70-hole geometric bound. Every reserved address has one copy of
     that layout exactly when replay completes, the terminal test
     accepts, and the physical label matches. The packed histogram
     connection to the whole-board predicate remains open.

     Reusing the existing address bounds removed 24 lines of proof.
     In an A/B/B/A check of the physical-bin entry, the original used
     4.18–4.51 CPU seconds and 427–441 MB peak RSS. The shorter proof
     used 4.23–4.26 seconds and 404–424 MB. That gives a lower observed
     memory range with overlapping CPU times. This pass changed
     proof-check performance only.

     The trace entry checked in 4.51 CPU seconds with 340 MB peak RSS.
     Both new entries, the proof index and standard negative controls
     passed. The checker rejected traversing a blocked window and
     flipping the physical parity. A native three-column fixture
     agreed on both matching addresses, wrong parity, wrong hole
     count and terminal rejection at a tighter cap. The other 193
     entries retain their sources and imports. Independent kernel
     verification was skipped.


165. Discharge mask consistency at the production prefix merge.
     The native prefix splitter gives disjoint required and forbidden
     masks in every column. Every lower-cache window passes its
     conflict test, and the masks give consistent physical lower rows.
     For admissible scheduler limits in the 10×20 codec, the actual
     merge uses the prepared 12×10 table. Its completed receipt has
     the joint-budget lower assembly weight for the emitted spectrum
     under the existing digit arithmetic premises. A cutoff still
     carries the scheduler's transition count and peak sizes.

     The proof entry checked in 5.05 CPU seconds with 442 MB peak RSS
     at the pinned limits. A native fixture matched the count and
     counters for six cases, including exact counts of 1 and 323,602,
     a fuel cutoff, and a table cutoff. The proof index, focused
     entries and built-in negative controls passed. The checker also
     rejected a scratch replacement of the overlap test with a union.
     The 195 existing entries retain their source and imports.
     The local, board and top roof checks hit the CPU cap on both
     the preceding commit and this change. The full suite and
     independent kernel verification were skipped. Connecting the
     emitted spectrum to the complete physical upper language
     remains open.


166. Weight the packed spectrum by explicit physical layout counts.
     The proof accepts the direct reference read and packed lookup
     of each reserved label as separate contracts. Their common
     continuation count equals the length of the qualifying upper
     layout list. The paired sparse fold has the same joint-budget
     sum as weighting these list lengths by the lower assembly
     coefficients. A receipt law transfers this equality to an
     exact result and carries cutoff work and peak sizes unchanged.

     The new entry checked in 4.17 CPU seconds with 482 MB peak RSS.
     The existing native-key and native-reference entries passed
     individually. A single combined check exceeded the 10 CPU
     second cap, including an attempt to compose the whole production
     receipt. The committed laws accept the prerequisite proof values
     explicitly and rerun under the existing limit.

     The new entry, native mask receipt, upper physical-bin entry and
     both standard negative controls passed. The checker rejected
     a scratch reversal of the parity lanes. Native comparisons
     agreed at all reserved bins for a nine-column prefix, a fully
     fixed prefix and a zero-hole cap. Their weighted totals in the
     small lower test model were 1,063, 7 and 0. A zero-fuel run
     deferred, as expected. The full suite and independent kernel
     verification were skipped. The whole-board correspondence,
     digit arithmetic premises and adaptive traversal remain open.


167. Reconstruct a complete roof board from its two physical bands.
     Splitting and joining are inverse on rectangular grids, including
     an empty band. At the production cut the upper bytes are the
     native column masks shifted down by 12. The top-first lower
     sweep reads the very same cells using the reversed row index.
     The two mask tests recover the full prefix predicate. Catalog
     population adds across bands for every board, and the catalog
     hole count adds the lower vacancies and upper holes whenever
     every column reaches the cut.

     The three new entries checked in 1.01, 7.31 and 4.25 CPU seconds
     with 182, 530 and 503 MB peak RSS, respectively. All three,
     the weighted layout entry, the proof index and both standard
     negative controls passed. The checker rejected shifting the
     upper band by one extra row. A native 10×20 fixture recovered
     the original board at the production cut and at both endpoints.
     Its native upper bytes, 112 occupied cells and 78 holes agreed
     with the split counts. The full suite and independent kernel
     verification were skipped.

     Full structural row gates and the raw upper placement test
     still need to be matched to the executable exclusion predicate.


168. Identify the catalog's full and empty row gates across the cut.
     The catalog's raw row intersection and union agree with the
     physical row reductions. With an occupied top row, its prefix
     occupancy test requires every represented row to be occupied.
     The 10×20 structural gate then equals the lower sweep's strict
     population interval, the upper zero-common and 255-occupancy
     gate, and the unchanged numeric budget. Folding a represented
     upper byte word into the actual terminal cursor gives the same
     upper gate, with its existing ceiling-run, right-wall and hole
     tests.

     The three new entries checked in 0.48, 1.13 and 2.18 CPU
     seconds and used 143, 200 and 273 MB peak RSS, respectively.
     The weighted layout entry, proof index, and standard negative
     controls also passed. The checker rejected replacing the
     eight-row occupancy mask by a seven-row mask. Native fixtures
     admitted a known board and rejected an empty row below the cut,
     a full row above it, and a tighter cap. The empty-top fixture
     demonstrated the need for the top-row premise. Native terminal
     fixtures separately agreed on the valid word, full and empty
     upper rows, and cap rejection. The full suite and independent
     kernel verification were skipped.

     A native A/B/B/A comparison repeated twice tested using the
     already proved prepared cache in place of the lower-cache
     guard. Each run made 4,096 fully fixed queries and 1,024
     nine-column queries with caps 84 and 85. Both variants returned
     checksums 53,248 and 278,617,088. Baseline CPU time was
     1.15–1.21 s with 1,835,008 bytes peak RSS. The candidate used
     1.16–1.19 s with 1,818,624 bytes. The CPU ranges overlapped and
     the production path was retained.

     The full rolling placement path still needs to be matched to
     the executable exclusion predicate.


169. Connect the selected upper word to canonical roof exclusion.
     Replay factors into byte selection and a geometry run. Selection
     preserves the requested byte sequence and proves its stage count.
     With the compiled catalog, the geometry run tests each rolling
     window, all three padded wall windows and the direct physical
     ceiling row. If the options select the word and its physical
     columns equal those of the supplied roof board, the trace
     returns that board's executable roof exclusion.

     The three new entries, terminal row check, proof index and both
     standard negative controls passed. A scratch mutation skipping
     the right wall failed the rolling proof. Native fixtures exercised
     the fixed-prefix selection, an unavailable byte, and a candidate
     visible only in the rightmost wall window. The full ordinary
     suite and independent kernel check were skipped.

     In an A/B/B/A proof-check comparison, a direct composition
     checked the canonical equality in 17.36–17.94 CPU seconds
     and peaked at 502–531 MB RSS. The retained composition checks
     the rolling equality before using the canonical scan law.
     It took 14.68–14.88 CPU seconds, about 16% less, and peaked at
     528–559 MB RSS. The native codec runtime was outside this
     comparison. Logs are under the ignored roof-prefix artifacts.

     The remaining join needs option selection for every eligible
     upper word and the full board's projection witness. The digit
     arithmetic and adaptive prefix correspondence remain open.

170. Prove that the native schedule selects every eligible upper word.
     The witness proves selection for ten columns with codes in
     16 through 255 and already matching the prefix's upper masks.
     Each stage reuses the native proof of one option for its code.
     The complete chosen word preserves every requested code in order.
     The prefix split and selection law share the same mask predicate.
     The proof changes add no work to the native counting path.

     The focused suite passed the new law, the canonical trace,
     the band prefix split, the upper-eight board law, the proof
     index and both negative controls. A separate native fixture
     agreed on both range endpoints, the adjacent invalid codes,
     wrong widths, and a fixed-prefix match and mismatch. The
     checker rejected weakening the lower byte limit to 15.
     The full suite and independent kernel check were skipped.

     The original board still needs to supply the upper range and
     projection witnesses. The native digit arithmetic and adaptive
     prefix correspondence remain open.


171. Prove the concrete full-board projection preserves roof exclusion.
     On a playable board with every column at height 17 or higher,
     zeroing the twelve lower rows keeps every column tall and
     keeps its shifted upper word. The resulting witnesses are
     sufficient for the canonical roof decision. The projection
     and the catalog band proof share the same column height
     predicate.

     The focused suite passed the projection, band population and
     hole totals, upper word availability, the proof index and
     both negative controls. The checker rejected shifting the
     upper band back by eleven rows. Two native fixtures with
     different roof decisions each agreed across 512 choices of
     lower masks. The full suite and independent kernel check
     were skipped.

     The full-board geometry proof still needs the native upper
     word's range witness and the identification of the selected
     word's physical columns with this projection.


172. Connect the native roof trace to the original full board.
     Height bounds yield the actual upper codes in 16 through 255.
     The selected codes reconstruct the same ordered physical lanes
     as the upper-board projection. For playable boards with every
     column at height 17 or higher and compatible upper prefix
     masks, Bend checks that the compiled trace equals the original
     board's canonical exclusion. The five-cell proof keeps the
     piece catalog symbolic until the final specialization so the
     complete composition fits the checker limit. Applying the
     same approach to the local pruning proof reduced the rolling
     checker entry's CPU time from 10.85–11.17 s to 8.85–9.07 s in
     A/B/B/A order. Peak RSS was 225–234 MB before and 216–242 MB
     after. Every check accepted the same public laws. The
     final full-board entry checked in 18.56 CPU seconds and
     peaked at 556 MB RSS.

     The focused checks, proof index, and both negative controls
     passed. Native CPU fixtures agreed on excluded and retained
     boards at the empty and fully fixed prefixes, and rejected
     heights 16 and 21 from the upper byte domain. A scratch
     mutation reconstructing the lanes one row too low failed
     the proof. The full suite and independent kernel check were
     skipped. The qualifying-word cardinality, native digit
     arithmetic and adaptive prefix counts still need to compose.

     A scratch Metal probe used the pinned compiler and the pure
     roof filter on deterministic boards. CPU and GPU runs each
     found 5,305 exclusions in 65,536 boards. With four CPU threads
     the small batch took 0.06 s wall. Metal took 2.01–2.22 s wall
     with a 512 MiB heap limit. At 1,048,576 boards the CPU found
     83,384 exclusions in 1.07–1.09 s wall. The larger GPU batch
     exceeded the 128 MiB heap configuration's minimum and Metal
     aborted the 512 MiB trials with an interactivity error.
     The project continues on CPU.


173. Characterize the reserved upper bin by the full-board filter.
     A successful trace carries exactly the raw byte word's row
     intersection and union. Reordering the terminal gates gives
     a one-or-zero occurrence test in terms of row coverage,
     physical hole cap and hole/parity label, and roof geometry.
     For a compatible playable tall board, the tested geometry
     is its original full-board exclusion. The row test also
     equals both the catalog upper gate and the eight-row grid
     predicate.

     The three entries checked in 4.76, 18.83 and 4.72 CPU
     seconds, respectively, under the existing limits. The focused
     suite, proof index and both standard negative controls
     passed. The checker rejected substituting a seven-row
     occupancy mask. A native CPU fixture admitted the matching
     bin once and returned zero for the conflicting prefix, hole
     count and parity. It also rejected an empty and a full row.
     The full suite and independent kernel check were skipped.

     The remaining count step is to lift these pointwise
     occurrences through the lower buckets and band bijection,
     then connect their full-board cardinality to the production
     arithmetic and adaptive prefix walk.


174. Identify the weighted prefix count with explicit completion pairs.
     For each reserved upper label, materialize the Cartesian product
     of its upper layouts and the lower buckets that pass the joint
     budget. The length of the resulting reference list is exactly
     the weighted sum, and the native receipt inherits that length
     under its existing contracts. The lower membership proof keeps
     one inspected admissible layout at its eligible population and
     zero otherwise. Each label's pair multiplicity is exactly its
     upper occurrence count times this lower result.

     The new entry checked in 5.67 CPU seconds at 536 MB peak RSS.
     The focused suite, proof index, and both standard negative
     controls passed. A scratch mutant that dropped the upper label
     contribution failed checking. On CPU the explicit pairs and
     weighted sum both gave one fully fixed completion, two when
     the last two bits were free (matching a direct scan of four
     boards), and zero at a tight hole cap. A repeated-pair control
     matched the product of three upper and two lower occurrences.
     The full suite and independent kernel check were skipped.

     The total still needs the membership and uniqueness theorem
     across all labels and transport through the full-board bijection,
     then the production arithmetic and adaptive prefix guarantees.


175. Prove pointwise membership across the complete pair list.
     For each pair, there is one possible reserved label, given by
     the physical holes and occupied-cell parity of its upper word.
     Summing both parities at every reserved hole count retains
     exactly the contribution at that label. An out-of-range label
     contributes zero. The upper-bin and filtered lower-layout laws
     give an exact zero-or-one indicator for the complete list,
     including prefix incompatibility, row eligibility and budget.

     The proof uses indexed evidence for the finite labels, so the
     result applies to runtime inputs as well as fixed fixtures.
     A board-specific projection uses the same native lower recipe
     and takes the geometry equality from the earlier full-trace
     theorem. The direct combined closure exceeded the fixed 20
     CPU second limit, so the two laws check separately. The new
     physical pair check used 7.58 CPU seconds and 555 MB peak RSS.
     The projection adapter used 7.44 CPU seconds and 594 MB RSS.

     The focused checks, proof index and standard negative controls
     passed. Removing the hole-label comparison failed the fold
     proof. A native CPU fixture matched direct classification of
     all four completions with two bits free. The two admitted
     boards each occurred once and the other two occurred zero
     times. A different upper prefix and an out-of-range label
     also returned zero. The full suite and independent kernel
     check were skipped.

     The pair-list membership proofs still need to transport
     through reconstructed full boards to cardinality, then
     connect to the production arithmetic and adaptive query.


176. Reconstruct every emitted roof pair as a whole board.
     The lower bucket sweep supplies an exact rectangular grid for
     each raw layout, with both lower round trips checked. The
     upper enumeration supplies a ten-column grid with eight rows
     whose packed values equal all the original native columns.
     The finite upper byte check covers every option code from 16
     through 255 before applying symbolic prefix masks. The complete
     prefix pair list transports the two witnesses through the budget
     filter, the product, and the reserved label scan. The resulting
     board projects to the original pair and the deterministic
     reconstruction recovers every originally projected board.

     A separate CPU-only scratch check used a 90 CPU second cap
     (120 wall seconds) to compose the canonical geometry and exact
     pair indicator in one invocation. It passed in 21.66 CPU
     seconds with 831 MB peak RSS. The ordinary suite used the
     20 CPU and 60 wall second limits per entry. The whole-board
     reconstruction entry checked locally in 6.75 CPU seconds
     with 525 MB peak RSS. The full and focused CPU runs together
     passed all 219 configured entries and rejected both standard
     negative controls. The optional independent kernel check was
     skipped. Scratch mutations that erased lower cells or dropped
     upper cells failed the round-trip proofs.
     A native CPU fixture at a 198-bit prefix recovered the two
     admitted boards from their original cells and rejected both
     other completions. The fixture used 0.10 CPU seconds and
     1.74 MB peak RSS.

     Remaining work is to identify the exact acceptance gates on
     the reconstructed grid, transport the counted pair population
     to canonical board cardinality, and discharge production digit
     arithmetic and adaptive-prefix correspondence.

177. Transport roof prefix counts to physical boards and canonical lower gates.
     The actual lower sweep prepends rows from the top down. A checked
     range identity shows its final raw layout is in bottom-first
     physical order for both accepted and rejected boards. Splitting a
     typed board therefore yields exactly the same pair as packing its
     columns and running the native inspection and upper shift.

     Reconstructing the explicit pair list preserves the weighted
     prefix sum and every board's occurrence count. The structural
     board comparator is sound and reflexive, and each board occurs
     zero or one time under the exact upper trace and lower budget
     predicate. Under the weighted-bin and native-budget contracts,
     exact native receipts carry that same board count and deferred
     receipts preserve their counters. The lower inspector agrees with
     canonical row eligibility, prefix masks and occupied cells.
     The slot bound never discards an otherwise accepted occupied
     total. With compatible upper masks the lower gate uses the entire
     canonical prefix. Upper trace hole and occupancy totals match
     the catalog for the same columns.

     The final population entry, including the receipt law, used 10.25
     CPU seconds with 664 MB peak RSS. The canonical lower and full-prefix
     entry took 12.78 CPU
     seconds with 883 MB peak RSS. The 198-bit native fixture matched
     both projections on all four completions and found exactly two
     boards. The merge receipt at depth 2 and fuel 32 returned 2.
     With fuel 0 it returned deferred. The fixture also matched the
     lower and full-prefix observations and upper catalog totals and
     rejected a conflicting lower prefix bit and empty or full lower
     rows. It used 0.50 CPU seconds and 2.49 MB peak RSS. Shifted-row
     and omitted-row-gate mutations failed the checked laws. Together
     the full and focused CPU runs passed all 225 configured entries
     and rejected both standard negative controls. The optional
     independent kernel check was skipped.

     Remaining work is to finish the upper availability and row-gate
     correspondence and combine both bands' observations into the
     canonical catalog and roof membership tests. The production digit
     arithmetic and adaptive-prefix guarantees remain open.

178. Close the upper admission and catalog budget laws.
     Successful selection and replay require that each upper byte
     came from its actual prefix options. Each selected byte lies
     in 16 through 255 and satisfies both compiled masks. The lower
     byte bound implies height seventeen in the original column.
     Together with the earlier forward bound this makes the
     height requirement exact on playable boards. The guarded
     geometry law applies the canonical roof decision with
     compatible upper masks and returns false outside that domain.

     The upper parity label and the canonical lower population
     enforce precisely the full catalog hole and parity budget when
     all columns reach the band cut. The 10-by-20 grid produces the
     exact playable game board in column order. A canonical roof
     exclusion implies the occupied top row needed by the catalog
     row law.

     The first combined geometry proof was close to the routine CPU
     cap, and the older bin entry timed out when it also imported the
     new proofs. Abstracting the Boolean split and isolating the new
     admission and guarded geometry laws kept the final checks within
     the 20 CPU second limit. The final guarded check used 17.42 CPU
     seconds with 633 MB peak RSS. The budget check used 12.30 CPU
     seconds with 887 MB peak RSS.

     The native CPU fixture matched the canonical roof on a compatible
     board, rejected an upper prefix conflict and columns at heights
     16 and 21, and admitted the height-17 boundary. It rejected a
     nine-column layout. The game projection recovered the exact
     native columns and was playable. Both budget implementations
     agreed on the admitted, excessive-hole and odd-cell cases.
     Mutations that admitted incompatible options or ignored upper
     parity failed the proof checks. The full and focused CPU runs
     passed all 230 configured entries and rejected both standard
     negative controls. The optional independent kernel check was
     skipped.

     The remaining occurrence proof must combine the canonical band
     checks and show that the native upper-label guards are redundant
     when the canonical roof and budget gates pass. Production digit
     arithmetic and every adaptive prefix query still need a single
     verified receipt contract.

179. Prove exact canonical board occurrences.
     For an arbitrary physical 10×20 grid, prefix, and hole cap,
     the reference population includes the board once exactly when
     every column reaches height seventeen, the board matches the
     prefix, the canonical roof filter excludes it, and the
     structural catalog accepts it. Otherwise it occurs zero times.
     Successful geometry implies the fixed upper-hole bound and a
     passing joint budget implies the configured upper-hole bound.
     The two physical row gates and the joint budget recover the
     full catalog decision.

     The composed law passed `make verify-roof-canonical` in 36.18 CPU
     seconds and 33.62 wall seconds with 1.48 GB peak RSS. Its dedicated
     limit is 60 CPU and 120 wall seconds. The routine check limits
     remain 20 CPU and 60 wall seconds. The optional independent
     kernel check was skipped.

     A native CPU fixture enumerated all four and all 256 completions
     of two prefixes at hole cap 85. The canonical predicate, explicit
     population, and native merge receipt agreed at two and 128
     excluded boards, respectively. Point checks also agreed on one
     admitted board and four rejections covering prefix, odd cell
     count, hole cap, and column height. Bend rejected a mutation
     that changed the canonical floor to eighteen. The resumed
     routine suite covered all 233 entries and rejected both
     standard negative controls.

     The production digit arithmetic and adaptive counter must still
     be tied to this exact population for every prefix.

180. Connect a completed fixed-limit merge to the physical population.
     At each reserved label the raw reference histogram and the native
     scheduler use the same backward count. The compiled representative
     selection and reserved-label bounds now supply that comparison
     directly. The legal depth gate supplies the address depth bound.
     Combining the upper and lower receipts shows that a completed
     merge returns the exact reference population length. A cutoff
     reports Deferred with the original work and peak counters.

     The prefix bin entry passed in 15.86 CPU seconds with 935 MB peak
     RSS. The composed `make verify-roof-receipt` check passed with
     the existing extended allowance. Its final run used 53.39 CPU
     seconds and 61.43 wall seconds with 1.59 GB peak RSS alongside
     the routine suite.

     The same receipt specializes to the actual digit radix. The
     fixed-radix proof discharges the guarded deposit, fused product,
     zero and one equations. It keeps the native addition, merge
     addition and row-weight scaling equations explicit. Attempts to
     derive these last equations from the factored versions made Bend
     expand the fixed radix during type conversion and exhaust its stack.

     Bend also proves that the adaptive middle branch uses the actual
     depth-ten, two-bins-per-slot merge report before any deferred
     fallback. That check used 4.89 CPU seconds with 488 MB peak RSS.
     Bend rejected a mutation that claimed the branch uses three bins
     per slot. The native CPU merge fixture reproduced 45,325,991,820
     for its eight-column prefix and confirmed separate table and
     transition budget deferrals. All 235 routine entries passed. Two
     checks that exceeded their CPU limits in parallel passed on serial
     retry. Both routine negative controls were rejected. The optional
     independent kernel check was skipped.

     The direct and row-corrected branches still need correspondence
     proofs.

181. Verify the direct histogram and physical board receipt.
     The direct upper readout now takes its digit radix explicitly.
     The existing counter entry points pass the same fixed radix as
     before. With the radix symbolic, Bend checks that the native
     upper spectrum is read from the raw reference histogram in
     reserved hole and parity order. Each reference bin counts the
     physical upper layouts. The lower assembly and budget laws use
     those counts to prove the actual adaptive direct receipt.

     The fixed-radix proof establishes the digit lift, guarded deposit,
     fused product, and seed values. It still assumes the scatter
     addition and scaling equations. The empty-option shortcut and
     the row-corrected path remain open.

     The ordinary histogram check used 4.69 CPU seconds and 505 MB
     peak RSS. The composed receipt passed with 66.33 CPU seconds
     and 2.62 GB peak RSS after increasing its CPU allowance from
     60 to 90 seconds. The routine check budget is unchanged.
     Bend rejected a mutation that omitted the histogram bins.

     The full native merge fixture agreed with the previous build.
     Exhaustively checking 983,040 candidate final columns reproduced
     323,602 exclusions for the nine-column prefix, split into 155,289
     and 168,313 by the next bit. At 1,200 native direct queries per
     batch in A/B/B/A order, every batch returned 258,881,600 as the
     sum of the counts. Baseline CPU time was 0.49 seconds in both
     batches and candidate CPU time was 0.48 seconds in both.
     Peak RSS was 1,769,472 bytes in all four batches. The pilot
     showed no material throughput or memory change.

     All 236 routine checks and all three extended checks passed.
     Two reference proof callers needed the updated readout signature
     and passed on retry. Both standard negative controls were rejected.
     The optional independent kernel check was skipped.

182. Prove the public adaptive option gate.
     Valid public queries reach the dispatcher with the actual
     compiled column check and both workload limits. The stage
     construction preserves each option set. If any set is empty,
     every upper label has an empty layout list and the full
     excluded-board population is empty. The actual counter returns
     exact zero at any fuel value, including zero.

     Passing the radix factors through dispatch lets Bend check the
     public call without expanding the radix. The multiplication is
     performed on the direct path. The new laws passed the routine
     gate in 9.96 CPU seconds and 655 MB peak RSS. The extended
     direct receipt rechecked in 58.65 CPU seconds and 1.88 GB peak
     RSS, compared with 66.33 CPU seconds and 2.62 GB in the previous
     checkpoint. The other two extended proof checks also passed.

     The native fixture returned zero for four empty top bits in the
     tenth column at zero fuel and rejected a 201-bit prefix as
     unsupported. Bend rejected a mutated shortcut that returned one.
     Four alternating batches of 1,200 direct queries returned the
     same checksum. Baseline CPU time was 0.51–0.54 seconds per batch
     and candidate time was 0.53–0.54 seconds. Peak RSS was 1,769,472
     and 1,785,856 bytes respectively. These samples show no clear
     throughput change. All 237 routine entries passed and the two
     standard negative controls were rejected. The optional independent
     kernel check was skipped.

183. Verify row-correction receipts at one recursive step.
     The production correction returns the first non-exact receipt
     in whole, empty-row, full-row order. Given three sound exact
     counts it returns an exact canonical count for the mixed-row
     class. The proof reuses the checked wide-digit subtraction and
     the disjoint partition of one row. It covers deferred and
     unsupported children at all three positions.

     The routine correction entry used 7.30 CPU seconds and 579 MB
     peak RSS. Bend rejected a mutation that replaced a deferred
     whole result with Unsupported. Full recursive correctness still
     requires the relaxed leaf and forced-mask proofs.

184. Verify the native seven-row correction and its prefix pruning.
     The executor takes an explicit radix and a compile-time leaf
     callback. The native entry supplies the current prefix masks,
     key, cap and budget to that callback. The required radix equals
     the ordinary digit radix. The induction keeps the previous
     forced masks in every branch and applies the checked partition
     and receipt rule at each row.

     When all restricted columns have an admissible byte, the
     combined masks agree with every occupied and empty cell fixed
     by the prefix. A conflicting forced row therefore gives an
     exact zero leaf without attempting the merge. Every descendant
     inherits the conflict, so the native recursion would return
     exact zero for an entire pruned subtree. The combined theorem
     derives both skipped model counts from the leaf and physical
     partition contracts. No independent pruning premise remains.

     The full native fixture matched the previous build. Four
     alternating batches each ran 24 corrected queries on the
     eight- and nine-column prefixes. Every checksum was
     543,915,785,064, with 0.76 CPU seconds and 18,595,840 bytes peak
     RSS per batch. This pilot showed no CPU or memory difference.
     Bend rejected mutations that dropped the previous forbidden
     mask from an empty child or returned one for a conflicting
     leaf. All 239 routine entries and three extended checks passed.
     A routine CPU-limit retry passed serially. Both standard
     negative controls were rejected. The optional independent
     kernel check was skipped.

     The production fallback still needs exact canonical relaxed
     leaf receipts and a proof that its physical masked population
     satisfies the row partition. The adaptive and dense prefix
     invariants remain open.

185. Partition the physical population used by relaxed row correction.
     The reference selects upper words by the original prefix and
     roof geometry. Each word carries its count of lower layouts
     meeting the combined hole and occupied-cell parity budget.
     The proof identifies the native forced-bit update with checking
     a physical row while preserving every previous mask. A nonempty
     word cannot have a row that is both full and empty. Splitting
     each contribution by the row’s three cases preserves the total
     for any fixed population, including this full-height model.

     Native runs on three nine-column prefixes agreed with the
     reference for the relaxed, forced-empty, forced-full and
     corrected counts. Two fixtures had nonzero uniform classes.
     The relaxed count fell from 4,538 to 3,679 on the empty-row
     fixture and from 428,735 to 213,207 on the full-row fixture.

     The weighted partition took 8.23 CPU seconds and 593 MB peak
     RSS. The concrete population check took 11.65 CPU seconds and
     688 MB peak RSS. All 241 routine entries and all three extended
     checks passed. Bend rejected both standard negative controls
     and a mutation that dropped an existing forbidden mask.
     Independent kernel verification was skipped. No executable
     codec path changed.

     The remaining proofs must connect exact native relaxed-leaf
     receipts to these counts in the supported domain and identify
     the corrected root with the canonical full-board population.

186. Specialize the correction theorem to one full-height query.
     Every descendant carries the same prefix masks, key, hole
     cap and fuel. Only the forced masks and table depth change.
     The recursive proof and its zero-branch arguments now take
     leaf correctness for that query alone. The full-height
     theorem uses the physical partition directly and binds the
     leaf premise to the compiled masks for that query.

     The composed proof passed the routine check in 10.40 CPU
     seconds and 826 MB peak RSS. Four CPU workers completed all
     241 routine checks. All three extended checks and both
     standard negative controls passed. A six-row mutation
     exhausted its extended budget before reporting a verdict.
     Independent kernel verification was skipped. Exact masked
     leaf receipts and canonical root correspondence remain open.

187. Finish the 90-hole empty-prefix count with a longer CPU budget.
     The CPU-only native `Bound.exact` run used the 10×20
     full-height key with a 90-hole cap and one billion transition
     units per leaf. The process finished in 849.77 CPU seconds
     and 959.15 wall seconds, below its 1,200 CPU second cap, and
     peaked at 209,125,376 bytes RSS.

     The run reported 7,629,856,076,530,984,872,264,220,937,949,315,628,126,845,522,274,452,297,501
     excluded IDs out of a structural capacity of
     408,796,735,418,215,333,920,538,135,347,489,639,987,309,183,030,581,643,405,418.
     The removal share was 1.866418054617%, within the prior
     measured interval for this key. The remaining
     401,166,879,341,684,349,048,273,914,409,540,324,359,182,337,508,307,191,107,917
     IDs require 198 fixed-width bits, down from 199. Independent
     integer arithmetic reproduced the subtraction and widths.
     These are native-run results. Universal native-leaf and dense
     codec correspondence remain on the proof frontier.

188. Verify the forced-row schedule against the physical leaf count.
     Restricting every allowed byte list before the geometry walk
     gives the same list as filtering the finished physical layouts.
     The proof preserves the order, column bits, and lower-board
     weight of every retained layout. Summing the restricted list
     gives the masked count at row depth zero, which is the model
     used at a leaf of the correction recursion.

     The proof is parametric in the shape plan and lower polynomial.
     This keeps the checker from expanding the full 12-row assembly
     while it checks the masking theorem. The focused check used
     10.52 CPU seconds and 708 MB peak RSS.

     The native leaf agreed with the reference on 12 queries across
     three nine-column prefixes. The fixtures include unrestricted,
     forced-empty, forced-full and contradictory masks. The two
     nonzero uniform counts were 859 and 215,528. Bend rejected a
     mutation that kept a physical entry despite a failed mask.
     All 242 routine entries passed, including three serial retries
     at the ordinary CPU budget. All three extended proofs passed
     and both standard negative controls were rejected. Independent
     kernel verification was skipped. Native canonical receipt
     soundness for the masked schedule remains open.

189. Verify the native relaxed scheduler for forced-row queries.
     The forced masks preserve the number of column option lists.
     Every byte selected by the actual compiler contributes at
     most seven holes. With at most ten columns, those facts give
     the scheduler its 70-hole bound. The plain prefix and forced
     schedule proofs now share the same seed and layer argument.

     For each reserved hole and parity bin, a closed relaxed
     spectrum carries the backward recurrence’s exact count under
     the existing digit-addition equations. The next comparison is
     between that recurrence and the weighted physical layouts.
     The native lower-band join and canonical leaf receipt still
     need to be verified for the relaxed path.

     The focused scheduler proof used 10.18 CPU seconds and
     872 MB peak RSS. All 35 dependent routine entries passed,
     including two serial retries under the ordinary CPU cap.
     The other 207 passed on identical inputs in the preceding
     check. All three extended checks passed and both negative
     controls were rejected. Independent kernel verification was
     skipped. This was a proof-only change.

190. Identify relaxed scheduler bins with physical upper words.
     The physical enumerator can emit a lower-board weight or the
     indicator of a selected hole and parity label. For labeled
     counts it applies the same cap pruning as the scheduler.
     The proof keeps the actual byte word while using the checked
     representative equivalence at every interior and right-wall
     decision. Holes and occupied-cell parity stay tied to the
     original bytes across every transition.

     The compiler supplies the required geometry certificates for
     any option list. With those certificates and the scheduler’s
     digit-addition premises, each reserved bin of a completed
     native masked spectrum equals its physical multiplicity.
     The next step is to sum these multiplicities against their
     lower weights and prove the canonical native join receipt.

     The native fixture matched all 568 reserved bins across
     four schedules. The unrestricted, forced-empty, and
     forced-full schedules had 213, 107, and 106 physical upper
     words. Contradictory masks left every bin empty. Bend rejected
     a mutation that assigned the opposite parity to each word.

     The composed bin proof used 30.78 CPU seconds and 978 MB
     peak RSS under `make verify-roof-bins`. Parameterizing the
     representative bound avoids repeatedly expanding fixed-width
     geometry during the inductive proof. Its composed entry
     runs under the 60 CPU and 120 wall second extended gate.
     All 242 routine entries and all four extended checks passed.
     Both standard negative controls were rejected. Independent
     kernel verification was skipped.

191. Verify the weighted physical sum of the relaxed bins.
     A single roof layout contributes to exactly one hole and
     parity bin. The lower population uses only that parity.
     An upper word over the cap has no eligible lower completions,
     and adding another byte cannot decrease its hole count.
     The finite dot product is additive across branches, so the
     guarded bin counts give exactly the weighted physical total.
     The checked corollary uses the actual forced-row compiler and
     its byte and stage bounds for a ten-column query.

     Four native leaf fixtures matched the weighted dot product
     and the physical reference. Their counts were 323,602, 859,
     215,528, and zero. Four further comparisons used a positive
     synthetic lower polynomial to exercise cap cutoffs, including
     nonzero totals of 151 and 938 at caps 35 and 38. The reference
     and dot product agreed on all eight fixtures. Bend rejected
     a mutation that removed the hole-label equality test.

     A separate law equates the dot product with the native
     paired readout order, including its odd-before-even ordering.
     The readout order matched the same eight fixtures. The new
     routine entry used 12.47 CPU seconds and about 1 GB peak RSS.
     All 243 routine entries and four extended checks passed.
     Both standard negative controls were rejected. Independent
     kernel verification was skipped. The remaining proof must
     connect the native sparse digits to this total and verify
     the canonical join receipt.

192. Verify the native masked join and its guarded scan.
     The sparse readout contributes every reserved label at its
     exact physical weight, including labels omitted because their
     counts are zero. The production lower join therefore gives the
     physical count under the digit addition, scaling, deposit, and
     accumulation equations. The report proof also preserves
     transitions and peak scheduler sizes when a scan defers.

     The production scan uses this receipt when every column has
     options. The proof checks the actual geometry compiler and
     transfers the result through the production cache builder.
     The fixed-radix arithmetic specialization and the physical
     count for a scan with an empty option column remain open.

     Native runs matched four expected counts of 323,602, 859,
     215,528, and zero. The three compatible exact cases and two
     fuel cutoffs also matched the transition and peak counters.
     Both paths returned zero on contradictory masks. Bend rejected
     a mutation that advanced the hole label of an emitted term.

     The composed proof used 79.79 CPU seconds and 2.69 GB peak RSS
     on CPU under the 90 CPU and 180 wall second gate. All 244 routine
     entries and five extended checks passed. Both standard negative
     controls were rejected. Independent kernel verification was
     skipped.

193. Preserve canonical digits during bounded scaling.
     A factor at most the radix produces a carry smaller than
     the factor at every limb. The emitted digits stay canonical
     and the result uses at most one additional limb. The same
     bound applies to the factored implementation used by the
     roof-band weights.

     The two laws passed in 7.42 CPU seconds with 522 MB peak
     RSS. This supplies one operation in the proof that native
     counts fit the digit bound. The accumulated roof count's
     complete canonical digit proof is still open.

194. Verify the empty-option branch of the masked roof scan.
     If any column's compiled options are empty, the physical
     enumeration contributes no layouts. The production scan
     returns exact zero and reports zero work at every fuel budget.
     The proof shares the option guard with the plain prefix count.

     Nine CPU fixtures checked the scan and physical reference.
     They included three positive counts, conflicting masks, and
     single empty option sets at the first, middle, and last columns.
     Two smaller fuel budgets deferred on the nonempty schedule.
     Bend rejected a mutation that emitted a layout for an empty
     option set. The standalone proof used 13.52 CPU seconds
     and 766 MB peak RSS under the routine gate.

195. Verify the exact value of the production masked scan.
     Both paths through the native guard now have one value law.
     An exact result equals the population of the compiled masked
     schedule under the digit equations. The Boolean premise is
     equality to the actual guard and can always be instantiated
     with that guard and reflexivity. The scope includes depths
     through 31 and every fuel budget. A deferred result carries
     no count.

     The composed CPU check passed in 131.67 CPU seconds with
     2.99 GB peak RSS under the 135 CPU and 270 wall second gate.
     All 246 routine entries passed, including the new scale check
     and the final empty-option recheck. Both negative controls
     were rejected. The existing extended proof entries had no
     source changes in their dependency trees. Independent kernel
     verification was skipped.

     The fixed-radix attempt reached a checker stack overflow
     when unfolding the radix alias in the native addition law.
     The eleven-limb bound and the final recursive row-correction
     composition remain open.

196. Carry normalized digits through the native roof-band join.
     Chunked multiplication, guarded lower deposits, and the
     multiply-and-accumulate step preserve normalized digits.
     The full segmented lower lookup and band fold preserve
     their coefficient cache, and the exact native join report
     carries a normalized result. These laws require normalization
     of the coefficients and emitted upper counts. The native
     radix is checked to hold the 2,048 multiplier in the proof.
     Explicit call equalities keep the large unary radix out of
     comparisons in the weighted fold.

     A normalized exact value bounded by a canonical structural
     capacity inherits that capacity's digit limit. The source
     invariants and structural comparison for masked scans remain
     to be composed with the fixed-radix value proof.

     The operator check took 7.52 CPU seconds. The final join check
     and negative controls took 9.13 CPU seconds. Peak RSS was 511
     and 623 MB respectively. Three native fixtures covered
     zero, a product wider than a native word, and a joined count
     with two upper terms. The product proof rejected a mutation
     that retained a noncanonical zero limb. Both standard negative
     controls were rejected. Independent kernel verification was
     skipped.

197. Identify the masked value with the prepared correction count.
     For a full-height 10×20 row query, the physical masked
     schedule has exactly the prepared row model's weighted
     count at zero mixed rows. The proof uses the same lower
     assembly, upper plan and forced masks and transports the
     enumerated list before taking its count. It applies to every
     plan and does not consume fuel.

     The standalone composition passed in 32.64 CPU seconds with
     2.08 GB peak RSS. It has its own 60 CPU and 120 wall second
     check. The ordinary masked enumeration entry keeps its
     previous proof and budget. Applying the identity to the
     exact, normalized, bounded production leaf is still required
     before invoking recursive row correction.

198. Bound lower-row weights and verify the native scale.
     Each row has at most as many free cells as mask columns.
     For at most thirteen columns each generated coefficient is
     at most 1,716. Legal-row filtering preserves that bound.
     The proof covers the actual binomial term writer used by
     the lower coefficient sweep.

     The production scale has its exact natural-number valuation
     at the configured radix. For factors within the lower-row
     bound, it also preserves normalized digits. The proof uses
     an explicit equality for the native entry call to avoid
     unfolding the large unary radix during comparison.

     The focused check and standard negative controls used
     7.60 CPU seconds and 515 MB peak RSS. The row-weight proof
     rejected a mutation that added 1,717 to each legal weight.
     Independent kernel verification was skipped.

199. Carry normalization from the lower coefficient seed to the native cache.
     A checked read uses the array invariant at the actual
     address. A scatter changes one coefficient using the
     bounded scale and normalized addition. The same invariant
     is preserved across each row and across the full sweep.
     The ten-column specialization discharges the mask width,
     seed, and scaling premises. The production cache builder
     inherits the resulting invariant through its checked
     prepared-cache equality.

     Native addition preserving normalization is the remaining
     premise of the cache law. The emitted upper counts and the
     structural capacity comparison remain open. The native
     scaling value equation is available separately from step 198.

     The routine proof and standard controls took 10.58 CPU seconds
     with 773 MB peak RSS. A native fixture matched three reference
     coefficients and found canonical digits in all 121 meaningful
     slots for each of two masks. The scatter proof rejected a
     mutation that emitted a noncanonical zero limb. Independent
     kernel verification was skipped.

200. Share the native array deposit proof between coefficient and histogram code.
     Any pointwise array invariant closed under addition survives the
     actual read, combine, and write. The lower-cache proof now uses
     this law for scatter updates.

     Both focused entries, the 11 affected routine entries, and
     the standard negative controls passed. The 135 CPU second
     roof-leaf check reached its cap during the parallel checks.
     Independent kernel verification was skipped.

201. Preserve normalized upper digits through bin updates and readout.
     Bend checked hole-cap filtering, parity shifts, and the native
     sparse merge under normalization-preserving addition. The same
     array law from step 200 covers both terminal histogram deposits.
     Reading the final histogram produces normalized join terms when
     every coefficient is normalized. Normalization across the full
     upper scheduler and the native addition equations are still open.

     Both focused entries and the standard negative controls passed.
     The bin proof rejected a parity-shift mutation that introduced a
     noncanonical zero digit. Independent kernel verification was skipped.

202. Bound the raw relaxed leaf through its masked schedule.
     The reference enumeration adds at most the product of its option
     counts times a uniform bound on the terminal weight. The actual
     masked compiler contributes at most 240 options per input column,
     so ten columns give at most 240^10 upper paths. Bounding the
     physical terminal weights and deriving the limb budget remain open.

     On the 10×20 cap-85 key, with upper row bit 0 required full, a
     native query at the fully fixed board
     `824278, 611405, 210933, 146939, 547125, 275546, 317309, 621688, 392811, 69639` returned relaxed count 1.
     The structural checker rejected the board, so the structural
     capacity of the complete prefix is zero. The nine-column prefix
     had relaxed count 215,528. This pins the structural comparison
     to the corrected count.

     The focused check and standard negative controls used 13.65 CPU
     seconds and 714 MB peak RSS. All 253 routine entries, the proof
     index, both negative controls, and all seven composed roof
     checks passed. Independent kernel verification was skipped.

203. Bound the sum of the physical weights in one lower row.
     For consistent masks, the accepted population weights are bounded
     by the sum of the corresponding Pascal row. The bound is two
     raised to the number of free cells. Empty and full row filters
     only reduce that sum. The focused Bend check, proof index, and
     both negative controls passed. Independent kernel verification
     was skipped.

204. Bound the entire relaxed masked count with the physical lower band.
     A coefficient can receive at most the 121 source slots times
     the aggregate row weight times the previous coefficient bound.
     The twelve-row assembly and the 121-term terminal fold give a
     uniform bound regardless of the upper label, parity, or cap.
     Bend checked the composition with the production masked schedule
     and bounded its formula by a symbolic power of two. The actual
     ten-column prefix masks give exponent 291. Consistency of their
     lower rows is available from the prefix validity theorem.

     The native digit fixture computed `240^10 × 121^13 × 2^120`
     and checked that it fits eight 37-bit limbs. The direct Nat
     fixture exceeded the native 48-bit immediate range; the wide
     digit version uses repeated checked small-factor operations.
     Direct normalization of the concrete comparison exhausted the
     routine budget. A larger scratch attempt was stopped at about
     9.1 GB peak RSS. The formal comparison to the configured radix
     and the canonical masked receipt remain open.

     All 254 routine entries passed after rerunning four entries
     against the final source. The proof index and both negative
     controls passed. All seven composed roof checks passed after
     retrying the relaxed join under its existing 90 CPU second cap.
     Independent kernel verification was skipped.

205. Fit the relaxed leaf ceiling within the native digit limit.
     A full word of maximum digits is one less than the corresponding
     radix power. This witness lets the existing comparison law convert
     a strict value bound into a digit-count bound for a normalized
     number. The configured upper and lower radix factors contribute
     at least 13 and 14 bits, respectively. The resulting 297-bit
     lower bound on eleven limbs exceeds the relaxed ceiling exponent
     of 291. Both arithmetic proofs stay symbolic at large values.

     Bend checked that a normalized native number with the exact
     count within the ceiling supplies the canonical eleven-limb
     weight required by row correction. The conditions still have to
     be supplied for each actual masked receipt. A separate assertion
     for eight limbs hit the ordinary CPU limit while expanding the
     full lower radix factor. The eleven-limb proof and standard
     negative controls passed. Independent kernel verification was
     skipped.

206. Specialize the canonical weight proof to native forced-row masks.
     The actual prefix supplies a consistent lower row mask and exactly
     ten columns. An equality relating the exact count to the assembled
     masked population transports its binary ceiling. With normalized
     digits, the resulting weight fits the native correction format.

     The combined proof and standard controls used 14.23 CPU seconds
     and 905 MB peak RSS. Exposing the exact assembly expression in the
     equality type avoided expanding a reference population during
     checking. A scratch mutation to seven digits was rejected by the
     binary budget check. All 255 routine entries, the proof index,
     both negative controls and all seven composed roof checks passed
     after bounded retries. Independent kernel verification was skipped.

     The composed prototype using the native prepared-receipt wrapper
     exhausted the checker stack. The isolated assembly conversion
     and the exact masked reference weight both checked. The radix
     wrapper for native addition also still exhausted the stack.
     The checked reference-weight law remains the arithmetic input
     for completing the native receipt proof.

207. Certify normalized exact receipts for the prepared masked count.
     The proof relates the 121-slot lower assembly to the prepared
     lower model through the slot-count equality. It uses the same
     upper byte masks and compiled plan on both sides. Given the
     exact count and normalized digits, the receipt has the eleven
     limbs required by row correction. Deferred and unsupported
     receipts carry no count.

     The composed Bend check passed in 141.54 CPU seconds and 2.46 GB
     peak RSS. The proof keeps assembly conversion separate from
     receipt inspection. Loading the proved masked-weight body also
     avoids the reduction triggered by the scratch law-only import.
     Independent kernel verification was skipped.

208. Compose the prepared receipt with the actual native scan.
     The theorem uses the configured digit valuation and the actual
     report from the masked scan. Its exact-count witness comes from
     the production scan law, including the zero receipt when a
     column has no options. Under the digit arithmetic and output
     normalization premises, the result satisfies the eleven-limb
     row-correction format for the compiled prepared count.

     The composed Bend gate passed in 151.39 CPU seconds and 2.71 GB
     peak RSS. The proof connecting the prepared count to the full
     recursive query still needs integration. The prepared-mask law
     passed its regular gate. A scratch bridge exceeded its resource
     cap when comparing the full query expressions. The native merge
     addition wrapper also still hits the checker stack limit.
     All 255 routine entries and all seven composed roof checks
     passed after bounded retries. Both negative controls and the
     proof index passed. Independent kernel verification was skipped.

209. Use one plan for the masked scan and the recursive count query.
     Reassembling its interior checks and border gives the same plan.
     Rewriting the prepared query with that equality lets the masked
     partition law apply without evaluating two copies of the plan.
     The theorem equates the masked population and the recursive
     reference at zero mixed rows.

     The composed prepared-mask gate used 34.10 CPU seconds and 1.43 GB
     peak RSS. Independent kernel verification was skipped.

210. Compose native masked scans through the seven-row correction core.
     Each leaf uses the prepared count for its actual forced masks.
     The production depth selection supplies the scan's range premise.
     The row and radix equalities carry the canonical receipt into
     correction. The configured scale, deposit and accumulation
     equations come from their existing checked proofs. Exact results
     from `Bound.corrected_fixed` therefore carry the canonical count
     of the seven-mixed-row model under the two native addition
     equations and leaf normalization.

     The composed gate passed in 255.66 CPU seconds and 5.04 GB peak
     RSS. The public prefix-length guard checked separately. The
     equality between its selected branch and the correction core
     still hit the checker stack limit. The checked result applies
     to the core called directly by the codec's fallback.

     Native 85-hole fixtures returned 323,602 at nine fixed columns
     and 45,325,991,820 at eight. A direct last-column enumeration
     reproduced the nine-column count in 12.8 CPU seconds with
     1.67 MB peak RSS. All 255 routine entries and all seven composed
     roof checks passed after bounded retries. The proof index and
     negative controls passed. Independent kernel verification was
     skipped.

211. Share the native layer invariant and verify both emission branches.
     A single checked slot insertion now carries either hole bounds or
     normalized digits. The initial occupied slot supplies normalized
     coefficients at any radix of at least two. An actual `Merge.emit`
     preserves them in the next layer or terminal histogram under the
     corresponding native addition closure laws. The focused check took
     9.62 CPU seconds and 789 MB peak RSS.

     The factored addition equation checked at the configured quotas
     with an explicit radix argument. Changing the statement to use the
     fixed native wrapper still overflowed the checker stack with a
     270-second CPU allowance, after about seven CPU seconds. The
     native addition equations and whole-scheduler normalization remain
     open.

     All 255 routine entries passed after a serial retry of the one
     entry that reached its CPU cap during the four-worker run. The
     proof index and both negative controls passed. Independent kernel
     verification was skipped.

     The deep masked-scan check reached the old 270-second CPU cap
     while other checks were running. The heavy budget now allows 330
     CPU and 420 wall seconds. With the other Bend checks finished, the
     retry passed in 254.34 CPU seconds, 238.54 wall seconds, and 4.30 GB
     peak RSS. All seven composed roof checks passed.

212. Verify normalized digits through the native grouped layer scan.
     The scan proof now accepts an invariant and a preservation proof
     for one original byte. The digit instance reuses native emission
     preservation through grouped choices, repeated source reads, and
     fuel exits. The hole-bound theorem uses the same scan proof. All
     three focused check entries and both negative controls passed.
     The focused checks used 16.80 CPU seconds in total and peaked at
     780 MB RSS.

213. Carry digit normalization through the actual masked spectrum.
     The existing scheduler induction now accepts the per-layer
     invariant. The digit instance starts with the native seed,
     preserves normalization through each intermediate layer, and reads
     normalized terms from the terminal histogram. Its inputs are the
     production forced-row option lists, with at most ten columns and
     depth at most 31. It uses the two native addition closure premises
     and a normalized one at the selected radix. The focused spectrum
     entry passed in 11.02 CPU seconds with 817 MB peak RSS.

     All 255 routine entries passed across the initial suite and
     focused reruns. Four callers needed the original hole-support
     slot-read signature, now provided by a specialization. Two
     routine checks reached their CPU limit under concurrent load
     and passed on serial retry. The proof index, negative controls,
     and all seven composed roof checks passed. The heaviest check
     used 279.45 CPU seconds and 3.54 GB peak RSS. Independent kernel
     verification was skipped.

     The lower cache and weighted join have separate normalization laws.
     Connect the actual cache snapshot to the join, combine it with
     the new spectrum law, and discharge the remaining native addition
     premises to close normalization for the prepared leaf. The
     direct attempt to pass a runtime array witness to the fixed
     weighted sum hit the checker stack limit.

214. Verify normalization of the weighted join on the actual cache.
     The array proof now carries the radix through its ordinary index.
     An update needs addition closure only at that index. The lower
     sweep and terminal histogram use the digit predicate directly.
     This keeps the fixed radix out of specialization of the recursive
     array proof. Explicit equalities also connect the accepted weight
     branch to its segmented loop before comparing digit invariants.

     The fixed weighted fold accepts a runtime array tree and its
     pointwise invariant. The native cache wrapper snapshots the actual
     array, runs the fold proof, and transports the result to the actual
     join using exact cache equality. Cutoff results and every completed
     weighted sum are covered. The focused proof run passed four entries
     and both negative controls in 37.48 CPU seconds total, with 898 MB
     peak RSS.

215. Verify normalized digits for the actual masked measure.
     Specialize the upper invariant at the configured radix and prove
     the ten-column mask width from the prefix generator. The join
     consumes the normalized cache built by the actual lower sweep and
     the normalized spectrum built by the compiled plan. If any option
     column is empty, the same result invariant checks the measure's
     exact zero. The theorem covers every full-height prefix mask and
     forced-row pair for layout depths at most 31, under the native
     addition closure premises.

     The integrated measure and the negative controls passed. The run
     used 13.89 CPU seconds with 803 MB peak RSS. Connect this theorem to
     the correction's leaf contract at each configured depth and
     establish the native addition equations and closure.

     All 255 routine entries and all seven composed roof checks
     passed. The relaxed join hit its CPU limit during the parallel
     run and passed in 80.33 CPU seconds on serial retry. The deep
     leaf check used 292.06 CPU seconds and 3.62 GB peak RSS.
     Independent kernel verification was skipped.

216. Supply leaf normalization inside the native row correction.
     Apply the masked measure law at the production depth selected
     for each number of fixed rows. The existing depth law gives
     the scan range premise and the full-height key equality
     transports the invariant to the exact correction leaf call.
     The corrected count now assumes only exact value and
     normalization preservation for each native addition operation.

     The composed leaf gate passed in 287.41 CPU seconds,
     324.36 wall seconds, and 3.59 GB peak RSS. The proof index and
     both negative controls passed. Comparing the configured radix
     alias with its expanded product still overflowed the checker in
     an isolated arithmetic test. Independent kernel checking was
     skipped.

217. Check the configured native addition laws.
     Keep the two radix factors available until both operands are
     nonzero. Both public adders keep their signatures, and the
     nonzero branch shares the existing carry loop. The generic
     factored call agrees with the explicit-radix addition.
     Composition with the existing arithmetic proofs establishes
     exact value and digit normalization separately for the actual
     native digit and parity-bin adders.

     The native default controls matched the preceding build byte for
     byte. All 16,384 suffix assignments in the exhaustive check
     produced the same 2,036 retained words, with zero failures.
     Four alternating six-board runs at eight fixed columns all
     round-tripped. User CPU was 0.38–0.40 seconds for the previous
     build and 0.38–0.39 for the new one, with about 2.4 MB peak RSS
     in both. These samples show no clear throughput change.

     Specializing the entire correction directly with the checked
     arithmetic still overflows the checker. The focused attempt to
     specialize masked normalization reaches the fixed-radix
     comparison between the lower table alias and the pointwise
     array invariant. The checked correction entry retains its
     arithmetic parameters, each of which now has a separate proof.
     An isolated checker experiment that compares identical child
     terms before unfolding them accepted the focused masked
     normalization proof. Pinned verification still uses the original
     checker. A mutation dropping the left operand failed the factored
     call proof under the pinned checker.

     All 255 routine entries and both negative controls passed
     across the suite and focused reruns. All seven composed roof
     checks passed. The conditional correction check used 261.98
     CPU seconds, 247.10 wall seconds, and 3.89 GB peak RSS.
     Independent kernel verification was skipped.

218. Prove normalization for the production lower prefix cache
     with the configured native arithmetic. Keep the radix symbolic in
     the sweep's array invariant, and transport the normalization
     proofs across the radix equality at each add and scale. The new
     law checks the actual builder for every full-height prefix and
     hole cap. The change is confined to the proof modules.

     All 255 routine entries, both negative controls and all seven
     composed checks passed across the suite and isolated reruns.
     The full-bin and relaxed-join checks reached their CPU limits
     during the parallel suite and passed in isolation. The deepest
     composed check used 294.83 CPU seconds, 340.58 wall seconds and
     3.57 GB peak RSS. Independent kernel verification requires the
     unavailable Lean 4.34.0.

     A focused scratch check accepted a grouped scan with a configurable
     proof index and witness. The native upper scheduler and finished
     correction still need the composed proof with the checked arithmetic.

219. Normalize every exact receipt of the native masked count.
     The grouped scan and scheduler share an index transition. Hole
     support advances by seven per column. Digit proofs keep the radix
     index fixed and use equality to justify the physical adders.
     This covers intermediate sparse merges, the terminal histogram,
     both option-guard branches, and the lower-band join. The native
     masked-measure law supplies the two checked addition closures.

     The focused checker accepted the production law in 13.85 CPU
     seconds, 11.49 wall seconds and 893 MB peak RSS. All 255 routine
     entries, both negative controls and all seven composed checks
     passed across the suite and isolated reruns. Three routine checks
     and the relaxed join hit CPU limits during the parallel run.
     The deepest check used 320.30 CPU seconds, 400.03 wall seconds
     and 2.69 GB peak RSS. Independent kernel verification was skipped.

     The refactor is confined to proof code. Exact canonical counts
     from the full row correction still need the value proof and
     normalization law in the same composed check. A candidate reached
     the parallel wall limit and is under isolated verification.

220. Discharge the remaining arithmetic premises of the fixed native
     row correction. Use the checked native masked-measure normalization
     at every correction depth. Supply the exact value equations for
     the native digit and parity-bin adders. The composed law now checks
     every prefix, hole cap and fuel value for the full-height key.
     Each exact receipt has canonical digits for the seven-mixed-row
     model. The law leaves resource cutoffs as non-exact receipts.

     The first parallel scratch attempt reached its wall limit.
     Isolated scratch verification passed with 258.94 CPU seconds,
     242.90 wall seconds and 4.66 GB peak RSS. The integrated proof
     passed the standard composed gate with 259.23 CPU seconds,
     242.30 wall seconds and 2.89 GB peak RSS. The proof index and
     negative controls passed again. The other checks do not import
     the two correction modules changed in this step. Independent
     kernel verification was skipped.

     Focused scratch proofs also established that the public adaptive
     counter calls the same correction core for large products and
     on deferral of the intermediate merge. The branch proofs have
     yet to be integrated. The corrected model's correspondence to
     the canonical board population and its structural capacity
     bound remain open.

221. Check both public adaptive routes into fixed row correction.
     The large-product route passes the original prefix, cap and fuel
     directly to the correction. The intermediate route gives the
     same correction receipt when the merge returns Deferred. Both
     proofs use the actual prefix and option guards. The existing
     zero and direct-count paths keep their contracts.

     All 255 routine entries, both negative controls, and all seven
     composed checks passed on CPU. The focused dispatch check took
     9.58 CPU seconds and 662 MB peak RSS. Independent kernel
     verification was skipped. The remaining count bridge identifies
     the corrected weighted model with canonical excluded boards.

222. Check the terminal weight of the corrected population.
     The seven row tests agree with the canonical row masks once the
     separated ceiling runs supply the eighth mixed row. The bound check
     in the canonical terminal adds no lost mass, since over-cap words
     already have zero lower-band weight. For each completed word
     represented by a packed grid, the two models contribute the same
     weight. This leaves the sum across the complete option schedule
     and its comparison to structural capacity to prove.

     The new routine entry passed in 14.03 CPU seconds with 843 MB
     peak RSS. The proof index and both negative controls passed.
     The other entries and seven composed checks passed in the
     preceding sweep and have no dependency on the new module.
     Independent kernel verification was skipped.

223. Compose the public dispatch with the proved native correction.
     For a supported full-height prefix, a large option product or a
     deferred intermediate merge now gives the checked weighted
     mixed-row count whenever the public counter returns Exact.
     The integrated composed gate passed in 264.32 CPU seconds,
     248.13 wall seconds and 4.11 GB peak RSS. The proof index and both
     negative controls passed. The correction modules are exercised
     by this gate. Independent kernel verification was skipped.

224. Carry the terminal weight equality through the complete option schedule.
     Every byte offered by the compiled column masks fits its eight-bit
     representation. The proof uses that bound to rebuild the packed grid
     at each leaf. It follows both the accepted child and the remaining
     choices, using the same geometry gate as the raw histogram. With
     any lower coefficient model, the corrected seven-row population
     equals the sum of canonical terminal weights over the actual schedule.
     The composed root check applies this to every full-height prefix
     with the production masks, compiled plan and assembled coefficients.
     The identification of that sum with the canonical histogram's
     hole-and-parity readout and the structural capacity bound remain open.

     The focused check and both negative controls passed on CPU.
     The focused test used 13.95 CPU seconds, 11.33 wall seconds and
     883 MB peak RSS. The integrated correction root check took 69.30 CPU
     seconds, 72.35 wall seconds and 2.16 GB peak RSS. Bend rejected a
     scratch mutation omitting the remaining choices at a branch.
     All 257 routine entries passed within their normal limits,
     with two unchanged entries rerun serially after parallel CPU
     cutoffs. Independent kernel verification was skipped.

225. Prove that the canonical histogram and the terminal-weight
     traversal give the same prefix count. A completed word deposits
     in exactly one reserved hole-and-parity bin if its terminal gate
     passes. The checked remaining-hole budget keeps every read within
     the geometric address range. Addition and the geometry gate commute
     with the weighted sum, so the result holds across every choice.
     The explicit layout readout uses the same bin counts and weights.

     The focused `make test` passed with both negative controls in
     18.88 CPU seconds, 17.11 wall seconds and 925 MB peak RSS.
     All other routine entries retain their sources and imports.
     The physical population composition and structural capacity
     comparison remain open. Independent kernel checking was skipped.

226. Connect the corrected prefix count to physical boards.
     The complete schedule proof and the canonical layout readout
     identify the same sum. The physical population theorem equates
     that sum with the number of reconstructed boards. The composed
     equality applies to every full-height prefix, hole cap and fuel
     parameter. The population's existing occurrence theorem identifies
     its members with the canonical ceiling exclusion and catalog gates.

     The composed check passed using 192.20 CPU seconds, 180.70 wall
     seconds and 4.01 GB peak RSS. The 90 CPU second check reached its
     limit. All seven existing composed checks passed. The proof index
     and both negative controls passed. Independent kernel checking was
     skipped. The structural capacity comparison and the dense native
     query proofs remain open.

227. Put canonical physical boards in the structural codec's word order.
     Encoding and decoding are inverse for every column count at 20
     rows. An exact collected leaf list reconstructs its source word.
     The catalog's reversed scan yields the same full-row mask,
     occupied-row mask, cell count and hole count as the grid.
     A separate theorem equates each compiled column observation with
     the corresponding top-first word prefix. These results supply the
     representation bridge for comparing the two prefix counts.

     The focused test and both negative controls passed in 7.18 CPU
     seconds, 4.95 wall seconds and 714 MB peak RSS. Existing proof
     entries retain their imports. Independent kernel checking was
     skipped. The population and prefix interval counts still need
     to be connected through the word representation.

228. Count exact word populations in the ordinary reference tree.
     The generic occurrence law partitions a word list at each actual
     next bit and counts exactly one completion for each admitted leaf.
     The interval law proves that a population whose words all match
     the fixed prefix has the same length after restricting it to that
     prefix and removing the fixed bits. Together the laws give the
     complete reference interval count from occurrence and prefix
     evidence. The physical population still needs that specialization.

     The focused Bend check used 7.04 CPU seconds, 4.76 wall seconds
     and 854 MB peak RSS. Existing routine and composed entries retain
     their proof sources. Independent kernel checking was skipped.

229. Prove the structural capacity bound for the physical roof count.
     Mapping every grid to its exact word preserves its occurrence
     count. The structural reference with an explicit prefix predicate
     uses the same admission, ceiling, and fixed cells at every leaf.
     It therefore counts the physical exclusions exactly. The
     structural capacity is the physical exclusion count plus the
     retained count for every full-height prefix. This leaves agreement
     with the corresponding subtree of the unrestricted reference and
     its native row-sweep weights to establish.

     The 90 CPU second scratch check reached its limit. The integrated
     composed check passed in 143.26 CPU seconds, 134.08 wall seconds
     and 4.36 GB peak RSS under the heavy allowance. No executable or
     existing proof entries changed. The index and standard negative
     controls passed. Independent kernel checking was skipped.

230. Prove the interval partition in the ordinary reference tree.
     A physical member observes the whole fixed prefix. The filtered
     and unfiltered removal predicates therefore agree on every leaf
     below that prefix. The physical population count is exactly the
     removed weight there, and subtracting it gives the retained weight
     for any full-height 10×20 prefix and hole cap. Walking that prefix
     from the reference root gives the same subtree. The native cursor
     visits the same bits, and a nonempty native query reads them in
     chronological order.

     The composed subtree check passed in 197.98 CPU seconds,
     219.12 wall seconds and 4.29 GB peak RSS. The native exhaustive
     target checked 16,384 suffix assignments, retained 2,036, and
     reported zero failures. All 262 routine entries, the proof
     index and both negative controls passed. Runtime sources are
     unchanged. Independent kernel verification was skipped. Native
     structural weights and adaptive receipts still need to supply
     the proved intervals to the complete rank/select plan.

231. Connect the small and completed intermediate counts to the public
     dispatcher. A legal small option product reaches the direct
     counter at the same key, prefix, and fuel. The intermediate path
     returns a completed exact receipt unchanged. The native route
     transports canonical receipt evidence to the actual query, and
     the structural partition proves that its zero-capacity shortcut
     returns a canonical zero exclusion count.

     The dispatch and route checks used 8.38 and 10.25 CPU seconds.
     Bend rejected a scratch mutation that returned one exclusion
     instead of zero on a structurally empty prefix. Specializing the
     direct arithmetic receipt with the existing native arithmetic
     proofs still overflows the pinned checker. All 262 routine
     checks passed after three unchanged entries were retried serially.
     The larger correction dependency hit the wall limit alongside the
     routine suite and passed its retry in 292.00 CPU seconds and
     297.98 wall seconds. No runtime code changed. Independent kernel
     verification was skipped. The candidate
     composition of the zero- and one-child physical counts reached
     the checker limit. Its scratch proof is retained for the deferred
     prefix-split fallback. The checked ordinary subtree partition
     still supplies the reference interval at each individual prefix.

     CPU performance prototypes preserved native outputs. A
     lower-band residue suffix array replaced the coefficient scan
     with one lookup. The dense exhaustive case still found zero
     failures, and six-board paired runs with seven and eight fixed
     columns had overlapping CPU and encode/decode timings.

     A sample of the full-root correction found substantial allocation
     cleanup in hash insertion and coefficient merging. A prototype
     using explicit hash-probe outcomes in place of the per-probe
     continuation retired 7.8% fewer instructions on a capped root scan.
     Both versions deferred at the same transition and had the same
     counters. The completed full-root relaxed count visited 26,219,040
     transitions with identical results and reduced retired instructions
     by about 0.6%. RSS stayed near 191 MiB. The last baseline overlapped
     proof checks, so the timing is unsuitable for a speedup claim.
     A four-thread prototype also evaluated the outer row correction
     and its uniform penalties in parallel. It reproduced the exact
     three-column count, with 13.65–13.84 s baseline user CPU and
     13.79–13.92 s parallel user CPU. The fixed columns already make
     the correction row mixed, so both penalties skip and this trial
     leaves speed on nontrivial parallel branches unmeasured. A
     synthetic test with an active uniform branch returned zero in
     both implementations. All three prototypes stayed in scratch.
     Raw logs are under `../artifacts/codec/roof-prefix/` in
     `suffix-bench/`, `probe-insert/`, and `parallel-correction/`.

232. Resolve a common prefix once for repeated roof-codec queries.
     The prepared interval keeps the same suffix cursor and enclosing
     rank offset. The proof checks both prefix branches, then verifies
     encoding and canonical decoding against the counted reference
     given exact split, suffix readiness and digit premises.

     A/B/B/A at the 10×20, 85-hole key reused the next two columns
     from the seven-column starting plan and the next one from the
     eight-column plan. Each run encoded and decoded the same six
     boards. Every enclosing ID matched the baseline. Milliseconds:

     | Starting plan | Mode | Build | Encode six | Decode six | Max RSS |
     | --- | --- | ---: | ---: | ---: | ---: |
     | Seven fixed columns | Ordinary | 122–141 | 3022–3116 | 3052–3085 | 18.36 MiB |
     | Seven fixed columns | Prepared slice | 666–689 | 5 | 4–5 | 18.36 MiB |
     | Eight fixed columns | Ordinary | 13–17 | 192–247 | 197–205 | 2.22 MiB |
     | Eight fixed columns | Prepared slice | 39–44 | 6–7 | 4–6 | 2.22 MiB |

     Preparation includes creation of the same enclosing plan used
     by the baseline. The proof check passed in 9.01 CPU seconds.
     Both timings had other local proof work running. The large
     differences establish the benefit on the shared-prefix batches.
     Full-root cold query latency and unrelated batches were not
     measured. The native guard checks rejected IDs just below the
     slice, at its end, and with a noncanonical digit representation.
     Bend rejected an isolated mutation that dropped the offset on a
     one branch. The standard dense exhaustive check passed with
     2,036 retained boards and zero disagreements across 16,384
     suffixes. Independent kernel verification was skipped. Raw
     measurements are in `../artifacts/codec/roof-prefix/shared-prefix/`.

233. Check the physical split between the two next bits. Project the
     prefix-bearing query to its hole cap when building the ordinary
     reference tree. The two child counts then use an identical rule
     and context. The composed Bend proof checks that physical boards
     counted at a parent prefix are accounted for exactly once in the
     zero and one branches whenever a bit remains.

     The generalized scope check passed in 6.54 CPU seconds. The
     composed subtree proof passed in 272.24 CPU seconds, 310.26 wall
     seconds, and 4.11 GB peak RSS using the existing heavy budget.
     Runtime sources are unchanged. Independent kernel verification
     was skipped.

234. Retry deferred roof counts on bounded next-bit prefixes. Exact
     probes are reused immediately. A deferred prefix can make two
     smaller requests, clamped to the remaining word length. Only a
     pair of exact receipts supplies a sum. The proof checks that
     every resulting exact count has the requested value and fits
     the canonical eleven-limb representation, under exact backend
     receipts, the prefix law and the count capacity premise.

     On the eight-column fixture the ordinary count at 8,000 fuel
     was 45,325,991,820. At fuel 1,000 per call, depth zero deferred
     and depth six recovered that same count. The retry also
     prepared the plan, assigned enclosing ID 31,239,388,450 to the
     fixture word, and decoded it back. The standalone receipt used
     1.38 CPU seconds and 18.20 MiB process peak RSS. The fixture
     validates availability at smaller per-call budgets and gives
     no total-work speedup measurement. The Bend proof entry and
     native fixture passed. Bend rejected a mutation omitting the
     right child from the sum. Independent kernel verification was
     skipped. Raw results are in `../artifacts/codec/roof-prefix/deferred-split/`.
     In a follow-up at caps 70, 75, 80, 84, 85 and 90, all six
     ordinary 1,000-fuel calls deferred and all six depth-six retries
     matched the exact 8,000-fuel count, including zero at cap 70.
     A separate zero-removal slice prepared successfully at zero fuel
     with an always-deferred counter and matched its enclosing ID.

     All 266 routine manifest entries passed across the two-worker
     sweep and the two focused retry entries. The proof index and
     both standard negative controls passed.

235. Derive retry readiness from local prefix evidence. The generic
     proof covers the exact depth clamp and both appended-bit steps.
     A caller supplies a receipt law for valid prefixes and a split
     law with a digit bound, instead of a recursive retry witness.
     The routine Bend entry passed in 8.40 CPU seconds. Independent
     kernel verification was skipped.

     On the 85-hole, eight-column fixture the ordinary probe at
     fuel 8,000 took 9–21 ms and peaked at 2.03 MiB. Depth-four,
     -five and -six retries took 53–54, 117 and 297–331 ms with
     per-call fuel 4,000, 2,000 and 1,000 respectively. Their peak
     was about 18.05 MiB. All returned the same exact count.
     Logs are in `../artifacts/codec/roof-prefix/retry-composition/`.

236. Prove that a representative column and ceiling bit determine the next
     relaxed geometry key. A scratch counter combined repeated hole and
     parity charges where its row summaries were already settled. Each
     native A/B/B/A query kept the 10×20, 85-hole key, the same initial
     prefix and fuel, and one CPU thread with GPU disabled. The two builds
     returned identical exact integers.

     | Fixed columns | Baseline query wall | Prototype query wall | Baseline user CPU | Prototype user CPU | Peak RSS, baseline / prototype |
     | --- | ---: | ---: | ---: | ---: | ---: |
     | Three | 18.73–19.08 s | 7.63–8.06 s | 14.01–14.39 s | 5.64–5.70 s | 68.5–68.7 / 68.5–68.9 MiB |
     | Six | 1.21–1.41 s | 0.54 s | 1.09–1.13 s | 0.46–0.48 s | 21.7 / 21.8 MiB |
     | Eight | 10 ms | 5 ms | below timer resolution | below timer resolution | 2.1 / 2.1 MiB |

     Other local checks ran during both builds' measurements. The root
     query and cutoff equivalence were outside this comparison. The
     production scanner still uses the original byte order, and the
     prototype stays in ignored artifacts. The ordinary relaxed merge
     check passed in 0.75 user CPU seconds. The checker rejected changing
     the proved successor to always mark an empty ceiling bit.
     Independent kernel checking requires the unavailable Lean 4.34.0.
     Reproduction sources and timing logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-prototype/`.

237. Check equal continuation scores for grouped relaxed bytes. The proof
     carries the shared geometry and ceiling bit through the actual
     placement gate and verifies the same hole/parity update for any
     continuation score and source label. The focused Bend check passed
     in 8.09 user CPU seconds. The whole-source, completed-stage and
     scheduler-score checks also passed. The checker rejected a mutation replacing
     the second byte's parity with the first byte's parity in the proof.
     Native retry reproduced its exact count, enclosing ID and decode.
     The routine manifest run checked 263 of 266 entries and both
     standard negative controls. The three entries that hit their CPU
     limit passed under the original limit when run in isolation.
     Independent kernel verification remains open.

238. Connect appending a native bit to the ordinary subtree route.
     Bend checks that appending one bit makes exactly the corresponding
     branch, for any starting route and prefix. The focused entry passed
     in 10.64 user CPU seconds. The separate physical retry composition
     exceeded the 330 CPU second heavy check. The checked route identity
     supports composing the child law at the route level, before
     expanding either side to physical board counts.

239. Finish the matched one-thread full-root pilot at the 10×20, 85-hole
     key. The plain and grouped scratch executables each returned the
     published exact exclusion, the integer starting `2640471081675413`
     in pass 96. The plain run used 846.62 s user CPU and 908.59 s wall.
     The grouped run used 642.80 s user CPU and 701.50 s wall. Peak RSS
     was 199.2 MiB in both runs. This is a 24.1% reduction in user CPU
     in the pair. The runs shared the host with other work. Logs are
     in `../artifacts/codec/roof-prefix/retry-composition/charge-prototype/`.

240. Add the opt-in relaxed scanner using counted ceiling, hole-charge
     and parity groups per representative column. Both scanners use the
     same traversal and row-correction machinery. The new proofs check
     multiplicities, original fuel units, the compact continuation
     score, spectrum scaling through a capped shift and both actual
     single-charge emission targets under their stated premises. The
     terminal proof derives the native address bound from the same
     geometric hole bound used by the plain path.
     Bend rejected a scratch mutation that dropped a repeated occurrence.
     The native suite passed, including charged counts of 1, 323,602 and
     45,325,991,820, a zero from incompatible masks, a fuel cutoff and an
     oversized-prefix rejection. The 266 existing routine entries
     passed across the manifest run and focused reruns. The three
     standalone charge entries passed in 7.74–8.39 user CPU seconds,
     and the standard negative controls passed. Keeping the charge
     laws in standalone entries removes their check cost from the
     ordinary scan's proof imports. The full charged scan and receipt
     invariant remains open. Independent kernel verification remains open.

     A/B/B/A of the implemented counter used one CPU thread, GPU off,
     the 85-hole key, identical prefix bits, and the same fuel. The three
     prefixes returned identical exact integers across builds.

     | Fixed columns | Plain count user CPU | Charged count user CPU | Peak RSS plain / charged |
     | --- | ---: | ---: | ---: |
     | Three | 13.54–13.78 s | 4.81–4.94 s | 68.8–69.2 / 69.3 MiB |
     | Six | 1.11–1.12 s | 0.35–0.37 s | 21.7 / 21.7 MiB |
     | Eight | 30–40 ms | 30 ms | 17.8 / 17.8 MiB |

     The paired dense benchmark passed both counters through the same
     focus, encoder and decoder. Each run produced the same six IDs in
     the same order and decoded all six boards. Seven-column plan setup
     fell from 145–149 ms to 76–78 ms. Eight-column setup fell from
     44–56 ms to 35–40 ms. The encode and decode timing ranges
     overlap across the paired batches.
     This comparison isolates the row-correction counter in both
     variants. The default dense codec keeps its adaptive dispatcher
     and the plain scanner. Logs and harnesses are in
     `../artifacts/codec/roof-prefix/retry-composition/charged-validation/`.

241. The implemented `roof-charged` executable reproduced the full-root
     exclusion and retained capacities from pass 96 for the 10×20,
     85-hole key. It reported the same 198-to-197-bit reduction. The run,
     including structural capacity readout, used 645.85 s user CPU,
     758.55 s wall and 199.6 MiB peak RSS on one CPU thread with GPU
     disabled. The printed capacities satisfy exact subtraction and the
     two adjacent power-of-two bounds. The raw receipt is in
     `../artifacts/codec/roof-prefix/retry-composition/charged-validation/root-charged.log`.
     The dense exhaustive fixture reported zero disagreements and the
     bounded-retry fixture reproduced the same count, ID and decode.

242. Prove the intermediate counted-charge scan against the original-byte
     reference. A complete source-slot expansion adds exactly the grouped
     contribution. Exact scaling and the checked grouping pass identify
     that sum with the guarded original-byte sum. The native occupied-span
     traversal adds those observations across every visited slot. For a
     ready source layer, the completed stage satisfies the existing
     whole-source continuation recurrence under the additive join and
     scaling premises. The prepared charges also preserve each original
     byte's hole cost bound for the terminal proof.

     The focused proof entries passed at the existing routine limits.
     Bend rejected changing the real expansion to discard all choices
     after the first group. The CPU-only native count suite passed. All
     ten extended checks from the preceding implementation pass finished
     successfully, including correction population, structural capacity
     and subtree counting. The charged terminal loop, preservation of
     stage invariants, and end-to-end charged prefix receipt remain open.
     Logs are in `../artifacts/codec/roof-prefix/retry-composition/charge-expand/`.

243. Compose complete charged intermediate and terminal scans. The
     charged scan preserves the destination's array shape, occupied
     span, open padding and next-stage hole bound. The terminal loop
     preserves histogram depth and gives the exact selected-bin
     observation across the occupied source. The scheduler proof
     preserves both layer premises and reproduces the relaxed backward
     count through the actual seeded masked prefix schedule whenever
     it completes. Its arithmetic premises are exact wide addition and
     scaling. The lower-row join, digit normalization and final public
     receipt still need to be composed for this backend.

     All 276 routine entries passed across the 272-entry manifest run
     and four standalone checks. Both standard negative controls and
     the proof index passed. The checker rejected shortening the
     charged occupied-source scan by one slot at
     `codec_roof_charged_scan_observation`. The executable used in the
     matched CPU benchmarks remains the same. Evidence is in
     `../artifacts/codec/roof-prefix/retry-composition/charge-expand/`.

244. Connect the charged scan to the physical lower-row join. For each
     masked scan with nonempty column options, the actual prepared cache
     and the sparse native histogram produce the weighted physical
     population with the exact digit arithmetic premises. A bounded
     scan preserves its cutoff, work and peak-size counters. The two
     counter paths share the prepared-cache proof. The composed charged
     entry passed in 162.77 user CPU seconds and 157.45 seconds wall,
     with 3.73 GB maximum RSS. The runtime executable is unaffected.

245. Bound every multiplier by the production column option count.
     Grouping and counting the charges preserve the total number of
     original bytes. Each individual multiplicity is bounded by that
     total, and each masked schedule produces at most 240 raw options
     per stage. The focused proof passed in 8.00 user CPU seconds. Logs
     are in `../artifacts/codec/roof-prefix/retry-composition/charge-join/`.

246. Share the native charged scan's invariant traversal. Bend now
     checks both hole support and digit normalization from the same
     slot reads, skip decisions and cutoff paths. The initialized
     masked scheduler emits normalized terms assuming normalized
     scaling through a multiplier of 240, digit addition and a
     normalized seed. The entry passed the routine check in 14.46
     user CPU seconds. A direct specialization with the configured
     native radix reached the machine stack limit. The production
     radix and lower-join normalization still need to be composed.

247. Verify the empty masked-query branch and lift canonical charged
     leaf receipts through the seven-row correction. The empty-option
     guard returns exact zero with zero work, and conflicting forced
     rows supply the zero branches needed by the shared correction
     induction. The composed traversal checks at a symbolic positive
     quota. It still requires the charged leaf proofs instantiated at
     that quota. Changing the production empty guard to emit one
     failed at the shared `run_zero` proof. The CPU-only native count
     suite passed, including the charged zero, exact counts and deferred
     cases. The plain relaxed-join gate passed under its existing budget
     after keeping its original proof path. The charged join recheck
     passed in 171.19 user CPU seconds. All 278 routine entries passed
     across the manifest run and focused reruns, with all 13 entries
     affected by the final edits rechecked. The proof index and both
     standard negative controls passed. Logs are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-join/`.

248. Specialize charged normalization at the configured native radix.
     Pass the radix as a symbolic index with an equality to the native
     arithmetic through emission, scan and scheduler stages. This
     prevents the checker from expanding the wide radix during each
     type comparison. The final proof uses the existing native
     normalization laws for scaling, addition, the seed and the
     lower-cache join. It covers both outcomes of the public mask
     guard. The composed entry passed in 20.76 user CPU seconds and
     the registered extended gate passed in 23.75 seconds under
     concurrent validation. The routine suite passed its 278 entries
     across the manifest run and two quieter reruns at the normal
     budget. The carried-over extended checks all finished successfully.
     Explicit single-thread CPU-only native validation covered the
     count fixtures and all 2,036 retained IDs in the exhaustive
     dense fixture, with zero round-trip failures. Both unsplit
     exact-value compositions reached the wall limit under concurrent
     workloads. Logs and the isolated diagnostic compiler are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/`.

249. Separate the charged prefix decision from the row-correction
     invocation. At a supplied quota, Bend checks that the guarded
     path preserves a canonical prepared receipt for fitting prefixes
     and returns unsupported after 200 bits. The routine proof
     entry passed in 9.93 user CPU seconds. Specializing the
     dependent receipt through the fixed-radix wrapper still reaches
     the checker stack limit. An A/B/B/A run of the six native
     charged fixtures used one CPU thread with GPU disabled and
     produced identical values and cutoff outcomes. Each batch used
     0.09 seconds of user CPU and the routed binary used 16 KiB
     more peak RSS. Logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/thunk-guard/`.

250. Check the physical value of each exact charged masked receipt
     under the arithmetic premises, including zero when a column has
     no options. The nonempty case reuses the existing lower join and
     the same cutoff receipt. The registered charged join check
     passed in 242.09 user CPU seconds and 3.94 GB maximum RSS.
     Moving the shared lower-join lemmas into a separate
     entry increased the plain composed check cost, so the checked
     plain proof path stays in place. The logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/minimal-value/`.

251. Verify the native restriction over a fitting slice of one
     column. A live endpoint before the boundary preserves both row
     masks and holds the exact concatenated partial word. Reading the
     last cell instead folds the completed word into both masks and
     resets the current word. The proof permits an existing partial
     column, untouched suffix columns, and any hole budget. The
     routine check passed in 10.98 user CPU seconds and rejected a
     scratch mutation replacing the occupied-row union with an
     intersection. Compose this law across arbitrary prefixes to
     supply the row-sweep invariants.
     The logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/`.

252. Compose the column update across any list of complete words.
     The native cursor consumes those words in order and returns
     their exact row intersection and union at every live endpoint,
     with no unfinished cells in the next column. The routine check
     passed in 10.67 user CPU seconds. The remaining bridge splits an
     arbitrary prefix into complete words and an optional final slice.
     Logs are in
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/rows/`.

253. Verify prefix geometry from the actual input list. The proof
     splits each column into a complete word and the untouched tail,
     or a partial word and its exact unread length. Restoring either
     split recovers the input. The catalog initial cursor then agrees
     with the independently packed intersection, union and current
     word whenever the native result is live. The proof covers
     empty prefixes and truncation at the board edge. The routine
     entry and smoke controls passed in 12.48 user CPU seconds.
     Bend rejected a scratch splitter that dropped the untouched tail.
     Logs are under
     `../artifacts/codec/roof-prefix/retry-composition/charge-native/structural-fold/list-prefix.UHsVxM/`.

254. Verify exact native hole payment for a fitting column slice,
     then compose the payments across the actual catalog bit prefix.
     The reference charges a zero only below an occupied cell in
     the same column. The cursor returns the total initial budget
     less those charges or rejects exactly when the budget cannot
     pay. The catalog law fits every supported height and uses the
     native initial balance. The registered entry passed in 10.70
     user CPU seconds including both smoke controls. Bend rejected
     a scratch model that omitted the debit of a complete column.
     The 280-entry suite at `3423e4b7` also passed, including a
     focused rerun after the roof trace guard hit its CPU limit.

255. Verify the native occupancy residue at every live catalog
     prefix. Counting only the consumed filled bits and reducing
     modulo the catalog modulus gives the observed residue. The
     implementation's increment and wrap are checked for moduli
     one, two and four. The single prefix proof entry checks
     geometry, payments and residue. It passed in 10.32 user CPU
     seconds including both smoke controls. Bend rejected a
     scratch occupancy model that skipped its filled-bit increment.

256. Compose geometry, payments and residue into the exact native
     acceptance test at an input prefix. The test rejects a failed
     payment and uses the observed masks and residue on live states.
     Whole column words recover their mask fold after flattening, and
     the streaming packed word agrees with the catalog's mask of its
     bottom-first bits. The proof entry and both smoke controls passed
     in 9.25 user CPU seconds. The carried-over extended roof checks
     passed, including the charged join and canonical digit checks.
     The row-transfer count and the complete catalog-statistics bridge
     remain open.

257. Split an arbitrary full-width board word into complete physical
     columns. The split has exactly the configured number of columns,
     flattens to the original input bits, and folds to the structural
     catalog's exact statistics. The proof reuses the existing typed
     word cut and the catalog's mask and drop laws. The registered
     check and both smoke controls passed in 9.92 user CPU seconds.
     The 280-entry snapshot at `f078813c` passed in full.

258. Discharge native numeric admission for all valid keys. The
     initial cap is at most 392, so nine bits suffice and converting
     the cap through a machine word preserves it. The debit bound
     shows why clipping the cap at the board size preserves every
     acceptance decision. Residue zero also agrees with the natural
     test for each of the three catalog moduli. The registered gate
     passed in 10.25 user CPU seconds with both smoke controls.

259. Connect the streaming structural decision to the original catalog
     at every complete word for every valid key. The catalog's mask,
     population and hole folds equal the prefix observations. The first
     whole column makes the two common-row mask seeds interchangeable.
     The registered check and both negative controls passed in 10.73
     user CPU seconds. Equality of the counted trees and correctness of
     native row transfers are still separate obligations.

260. Lift the complete-word theorem to equality of the catalog and
     residual reference trees. Follow the same bit route through both
     roots and compare the leaf labels. The existing uniqueness proof
     equates the two counted trees. At every valid prefix the count of
     its catalog subtree is the reference mass of the residual cursor
     after those bits. The registered proof and both negative controls
     passed in 15.30 user CPU seconds. Bend rejected a scratch proof
     that used the zero route in place of the one route. The native
     row sweeps still need to be proved against this common mass.

261. Verify the tracked sweep's local group bounds. The dropped count
     fits the actual loop limit exactly when it fits both the started
     columns and the hole budget. Choosing newly opened columns keeps
     the resulting active count bounded, and accounting for the
     distinguished column keeps the row population in range. Every
     affordable destination packs into the logical table at the
     computed residue. The minimum threshold arithmetic is shared with
     the value proof. Both registered proof entries and both negative
     controls passed in 11.53 user CPU seconds total.

262. Verify the actual tracked row deposit at an in-range logical
     destination. With a positive modulus, a fitting allocation and
     an affordable row, the destination slot fits the array and the
     native unsigned address preserves it. The observed read gains the
     contribution exactly at that destination, and the array depth is
     preserved. The check and both negative controls passed in 11.51
     user CPU seconds. The grouped loops still need a full weighted
     count invariant.

263. Verify both guards of the actual tracked row transfer and compose
     the two choices for its distinguished column. The observed slot
     gains the sum of their exact contributions under the additive
     valuation premise. Denied choices leave the table unchanged.
     The registered entry and both negative controls passed in 11.37
     user CPU seconds. The earlier frozen suite at `f077b9f6` passed
     all 280 entries and both controls.

264. Check the native nested loops against the exact two binomial
     sums under additive and scaling valuation. The source dispatcher
     uses the checked decoded bounds, skips empty coefficients and
     starts the loop at the exact affordable dropped-count cutoff.
     The registered check and both negative controls passed in 11.13
     user CPU seconds. The distinct frozen suite at `11194bad` passed
     all 280 entries and both negative controls.

265. Prove the full native tracked row advance under additive and
     scaling valuation. Each source read preserves the source table.
     Induction over the actual scan adds the grouped sum at each
     destination. The fresh-layer law starts this scan at zero in
     the actual allocated target. The final tally's numeric value is
     the sum along the selected residue lane. The registered entry and
     both negative controls passed in 9.93 user CPU seconds. A scratch
     mutation that repeated an opened count failed the group proof.

266. Verify the native tracked seed and factor the dispatcher's
     numeric contribution into a unit row weight times the source
     coefficient. The two binomial sums preserve this scaling.
     A sound zero test makes the skip branch contribute the same zero
     as ordinary multiplication. Thus the native source sum is a
     natural matrix update. Both registered checks and both negative
     controls passed in 22.82 user CPU seconds total.

267. Connect the initialized native scan to a natural coefficient
     vector through every row. Matching source reads imply matching
     matrix products, and every destination in the next vector has
     a checked native read. The final tally follows the bounded
     residue-lane ordinals and gives the same natural sum. This checks
     the entire tracked count-rows path under the stated allocation
     and arithmetic premises. The registered entry and both negative
     controls passed in 9.47 user CPU seconds. The frozen suite at
     `313fc1be` passed all 280 entries and both controls after the
     roof full-bin proof passed on its serial retry.

268. Specialize the whole tracked-count theorem to the actual scalar
     operations and to the wide add, scale, lift and zero test at
     symbolic radix factors. Direct substitution of the production
     factors and direct use of the fixed-radix operations both hit
     the checker's machine stack, so only the symbolic wide theorem
     is registered. The check and both negative controls passed in
     10.49 user CPU seconds. The scalar and wide native regression
     targets passed. A scratch change moving the actual initial unit
     to slot one failed the full tracked-count proof.

269. Count concrete suffix row words under every started-column mask.
     The labelled tree accepts exactly the requested dropped and opened
     quotas, every word has one such group, and each group has exact
     subtree counts. The product proof applies even when the two sets
     of columns are interleaved. Physical row population, next active
     count, and quota bounds agree with the grouped formulas. The
     registered ordinary entry passed in 14.34 user CPU seconds with
     both negative controls.

270. Verify that an individual physical suffix row projects to the
     grouped guard and destination for either first-column bit. The
     full hole check implies membership in both enumeration ranges.
     Rows in one group give the same contribution, so each matrix
     entry can use the exact counts of concrete labelled words under
     any compatible started mask. The registered entry and both
     negative controls passed in 14.01 user CPU seconds. A scratch
     mutation opening an already active column failed the labelled
     language proof. The frozen suite at `ebc86e22` passed all 280
     entries and both controls after the trace guard's serial retry.

271. Identify the tracked matrix entry with direct enumeration of
     all positioned suffix row words. Every typed word occurs once,
     and directly testing the words of a counted tree reproduces its
     count. Within a quota, summing physical contributions gives the
     matrix term. Exchanging the finite quota and word sums selects
     one group per in-range word. A word above the dropped-count
     cutoff contributes zero for both first-cell choices. The
     registered entry and both controls passed in 13.95 user CPU
     seconds. In isolation, omitting additional dropped groups
     failed the quota-grid law. The frozen suite at `c8a17083`
     passed all 281 entries and both controls on the first attempt.

272. Construct a physical reference sweep that expands each source
     occurrence into one successor for each admitted row and first-cell
     choice. It keeps the exact started mask. Every accepted successor
     fits the logical table and decodes to the same projected state.
     The empty seed and every repeated expansion preserve that property.
     The full one-layer histogram equals the sum of matrix weights over
     source occurrences. The focused entry and both negative controls
     passed in 14.23 user CPU seconds total. A scratch mutation that
     discarded the prior started mask failed the per-choice credit proof.
     The frozen suite at `3702fa4b` passed all 281 entries and both
     negative controls.

273. Group concrete source occurrences by their logical slots. A
     reusable finite-sum proof equates the literal weighted population
     with its dense dot product, including repeated indices. The
     actual matrix update gives the exact projected histogram at every
     row, from the verified empty seed. The tracked native count equals
     the final concrete residue tally under its existing arithmetic
     and allocation contracts. The focused entry and both negative
     controls passed in 14.48 user CPU seconds. A scratch mutation
     that counted only the first occurrence failed the column sum proof.
     The frozen suite at `110d7366` passed all 281 entries and both
     negative controls.

274. Identify the final residue-lane tally with direct acceptance of
     each concrete history occurrence. Exact division shows that a
     fitted slot contributes at the ordinal determined by its quotient
     if its remainder matches, and contributes zero otherwise.
     Swapping the finite sums preserves multiplicity, and decoding a
     projected slot recovers the occurrence's actual recorded residue.
     The focused entry and both negative controls passed in 15.94 user
     CPU seconds. A scratch mutation testing the next residue instead
     failed the per-occurrence proof.

275. Retain the selected full-width word at every step in the physical
     reference sweep. Erasing the recorded words gives the exact
     previous population in order, and the residue tally agrees.
     Every seeded trace has the expected number of rows and replays
     top-down to the saved state using the scheduled row constraints.
     The focused check and both negative controls passed in 16.47 user
     CPU seconds. The scalar and wide native row-sweep targets passed.
     The checker rejected both a trace that recorded a filled
     distinguished cell as empty and a replay that consulted the
     empty-cell gate for a filled cell. The frozen suites at
     `4330e787` and `b429d78f` each passed all 281 checks and both
     negative controls.

276. Prove exact membership of each full row sequence in the seeded
     sweep. A singleton counted tree isolates the requested row among
     all candidate words. Every matching parent replays to the same
     inspected state, so the next multiplicity is the parent count
     multiplied by the success test for the new step. The full induction
     gives one occurrence for successful replay and zero for rejection.
     The focused check and both negative controls passed in 14.17 user
     CPU seconds. Counting each success twice failed the insertion
     proof. The frozen suite at `fcf982f9` passed all 281 checks and
     both negative controls.

277. Encode the counted physical row traces in the catalog's
     column-major order at arbitrary rectangular dimensions. The two
     layouts round-trip, every decoded word has the required height,
     and the catalog extracts the exact transposed physical masks in
     right-to-left order. The residue-filtered encoded population has
     exactly one copy of each word whose replay accepts and no copies
     of a rejected word. Its length equals the physical tally. The
     focused check and both negative controls passed in 20.25 total
     user CPU seconds. The checker rejected both a column written
     bottom-first and a population filtered using the next residue.
     The frozen suite at `390ba58e` passed all 281 checks and both
     negative controls.

278. Verify the replay residue against the catalog's cell count.
     Every successful step preserves the correct remainder of the
     exact occupied-cell sum. Transposition and the catalog's
     column decoder preserve that sum. The required residue from
     `prefix_factors` accounts for occupied cells restored in the
     partial column. Under the exact consumed residue and restored
     cell split, the combined replay tests use the complete-board
     residue condition. The focused check and both negative controls
     passed in 16.29 total user CPU seconds. Removing the restored
     cells from the executable residue formula failed the prefix
     residue proof. The frozen suite at `9440ada9` passed all 281
     checks and both negative controls.

279. Derive the restored residue premises from the live prefix.
     The live cursor packs the consumed portion of the current column
     exactly. Reassembling the supplied physical words adds the unread
     cells to the cursor's consumed population, so its restored replay
     accepts precisely the catalog's whole-board residue on a successful
     sweep. The focused check and both negative controls passed in
     18.26 user CPU seconds. Zeroing the restored cells broke the
     partial-column cell-split law. The frozen suite at `67e5e398`
     passed all 281 checks and both negative controls.

280. Verify the catalog's full-row and internal-gap rules through the
     sweep's native row guard. The scan accepts arbitrary empty rows
     above the highest occupied row, including the empty board. The
     same guard on the pending row gives the whole-row decision when
     supplied exact completed-column flags and above-row occupancy.
     The registered focused check and both negative controls passed in
     2.23 user CPU seconds. An isolated mutation that ignored occupancy
     above the row failed the native guard proof.

281. Verify all three live prefix masks with the same physical-column
     induction. The open slice remains the input to residue restoration,
     and the completed columns give their exact union and intersection
     from the native initial masks. Both registered focused entries and
     both negative controls passed in 20.54 total user CPU seconds.

282. Verify the native row mask decoder against physical bit reads.
     Four fields read the required, forbidden, full and occupied masks
     at the given row. The fifth checks occupancy strictly above it.
     The focused check and both negative controls passed in 3.24 user
     CPU seconds. Including the current row in the above-row scan broke
     the law. The frozen suite at `e5fd0186` passed all 281 checks
     and both negative controls.

283. Recover physical occupancy on both sides of a sweep row.
     The completed-column fold agrees with the typed intersection and
     union of the supplied columns. Feeding those masks to the native
     decoder yields the physical row flags. Successful replay on the
     pending columns stores the exact columnwise union of its supplied
     higher rows. The two focused entries and both negative controls
     passed in 25.65 total user CPU seconds.

284. Verify the geometry of a replay step on the whole physical row.
     The completed masks agree with the ordered column grid and decode
     the current and higher rows exactly. The union of replayed pending
     rows supplies the other half of the above-row flag. The accepted-step
     law uses the joined physical row rule with the existing fixed-cell
     and debit gates. An isolated mutation that omitted higher pending
     cells failed the split-step proof. The final three focused entries
     and both negative controls passed in 38.71 total user CPU seconds.
     Sharing the grid operations avoids loading the replay closure for
     the geometric rectangle proof. The frozen suite at `05086344`
     passed all 284 checks and both negative controls. The scalar and
     wide native row-sweep fixtures passed at that revision.

285. Verify the catalog geometry through the entire physical replay.
     A row substitution now preserves the exact saved replay state,
     including rejection. The aligned replay splits into the catalog's
     full-row and occupied-prefix test on the joined board and the
     unchanged fixed-bit and hole-debit checks. The native completed
     column fold supplies the two exact masks for all rows, including
     empty prefixes. The composed entry replaces the separate completed
     and split-step checks in the routine registry. Both affected
     entries and both negative controls passed in 34.02 total user CPU
     seconds. An isolated mutation that checked only the pending
     rectangle failed the whole-board geometry proof. The frozen suite
     at `ad6695f6` passed all 284 checks and both negative controls.

286. Verify the row debit against the catalog hole count.
     A row charges precisely its empty cells with an occupied cell
     above them. Summing that term across rows agrees with the native
     column measure. A successful debit replay stores that total, and
     monotonicity replaces its repeated cap checks with one comparison
     against the final pending rectangle. The composed prefix admission
     law uses the full-board row rule, the supplied fixed-cell checks,
     and the catalog's pending hole cap. It replaces the geometry-only
     entry in the routine registry. The three focused entries and
     both negative controls passed in 43.85 total user CPU seconds.
     A scratch mutation that erased above-row occupancy from the hole
     charge failed. The frozen suite at `c3278dae` passed all 283
     checks and both negative controls.

287. Verify fixed-cell admission for the native prefix factors.
     The replay's fixed-bit predicate is an exact test of the first
     physical column. The generated masks pin every consumed top bit
     and leave the unread lower bits free. For a typed split of the first
     column, the native factor context accepts exactly when its top slice
     matches the consumed word. Other pending columns do not affect this
     result. An isolated mutation that forced unread cells empty failed
     at the native mask law. The three focused entries and both negative
     controls passed in 51.14 total user CPU seconds. The frozen suite
     at `9877ff12` passed all 283 entries and both negative controls after
     one serial retry.

288. Verify the original hole cap at the live cursor.
     The restored cap plus the completed columns' holes equals the
     initial cap clipped to the board area. Catalog measurement of
     the assembled continuation adds precisely those completed
     charges. The live pending comparison therefore agrees with the
     original whole-board comparison for any packed continuation at
     a valid key. The live residue proof now shares the same typed
     column decomposition. The three affected entries and both
     negative controls passed in 50.11 total user CPU seconds. The
     frozen suite at `558586d4` passed all 284 entries and both
     negative controls after two serial retries.

289. Verify structural replay at the actual live cursor.
     The decoded rows and the packed continuation have identical catalog
     statistics. The cell-count proof now reuses this law. The actual
     factor context supplies the completed-column geometry, and replay
     uses the original catalog hole cap on the assembled board alongside
     the joined grid's row tests and the fixed-cell test. The combined
     entry checks both earlier admission and budget proofs in one import
     closure. The three affected entries and both negative controls
     passed in 49.09 total user CPU seconds at ordinary limits. A
     scratch mutation charging leading empty cells as holes failed at
     the prefix budget proof. Exchanging the replay's occupied and full
     masks failed at the context equality. The frozen suite at
     `5844a6bc` passed all 285 entries after two serial retries.
     Both native row-sweep suites and the dense roof fixture passed on
     one CPU thread with GPU disabled. The exhaustive fixture checked
     all 2,036 retained IDs with zero failures.

290. Verify the catalog rule at the restored replay.
     Joining the completed-column rows and the decoded continuation
     reconstructs the exact decoded whole-board word, including when
     no column is complete. Catalog statistics therefore agree on
     both representations. The live replay's full-row, internal gap,
     hole and cell residue tests now compose to the original catalog
     rule for the restored suffix, with the actual fixed-cell check
     still explicit. The combined entry imports the checked live
     admission and residue proofs in one closure. Three affected
     entries and both negative controls passed in 44.27 total user
     CPU seconds. The unchanged masked admission entry had reached
     the ordinary CPU limit during a concurrent run and passed on
     the final serial run. A scratch claim substituting zero for
     the original hole cap failed in the composed proof. The prior
     snapshot at `3406de73` passed all 284 ordinary entries and both
     negative controls.

291. Verify exact reference-leaf admission for the restored suffix.
     The fixed-cell replay compares the actual packed candidate's
     top slice with the consumed bits. Comparing physical bit lists
     connects top-first packed words to bottom-first row replay.
     Restoring the consumed slice discharges the fixed-cell check.
     Collecting all board bits and collecting just the unread bits
     from the reference route's saved buffer give identical input
     to the catalog leaf. The composed entry now checks the fixed
     mask laws as part of the same import closure. That entry and
     both negative controls passed in 16.50 total user CPU seconds
     at the ordinary limits. A scratch change accepting arbitrary
     candidate top slices failed at the packed-top proof. The
     frozen suite at `619f96e3` passed 282 of 283 ordinary entries
     and both negative controls. Its standalone masked admission
     entry hit the CPU limit even on retry. That entry now checks
     inside the composed entry within the ordinary limit.

292. Verify the exact reference occurrences among unread suffixes.
     Stripping a fixed top slice uses the reference word population's
     bit partition. It preserves the occurrence of every restored
     suffix and preserves total length given support of the slice.
     An arbitrary unread word splits into the lower part of the open
     column and the untouched columns without loss. The encoded
     replay's occurrence law and the exact catalog leaf law now give
     one copy per admitted unread word and zero copies otherwise.
     The two affected entries and both negative controls passed in
     17.52 total user CPU seconds at ordinary limits. Inverting the
     stripped bit in an isolated control failed at the occurrence
     proof. The frozen suite at `e94069cf` passed all 282 entries
     and both negative controls.

293. Match the live replay population to the catalog subtree count.
     Each successful replay row satisfies its fixed-mask test.
     Decoding each emitted word, splitting the open column and
     comparing its fixed top slice prove support for the whole
     population. Stripping the slice preserves total length. The
     reference occurrence fold now accepts a context-dependent
     width and a readiness witness while retaining the original
     fixed-width interface. The live application uses that fold to
     obtain the exact count from the original saved prefix.
     The generic population and word interval checks and both
     negative controls passed in 7.73 total user CPU seconds.
     The composed count check passed in 17.90 user CPU seconds
     under the existing extended budget. It includes the prior
     standalone occurrence entry, which hit the routine CPU cap.
     A scratch mutation clearing the saved prefix failed the
     live count proof. The frozen suite at `da303c8a` passed
     all 282 entries and both negative controls after one retry.

294. Connect the actual tracked sweep to the catalog subtree count.
     The production splitter reconstructs the typed open column and
     untouched suffix. The native modulus decodes to the reference
     modulus. Both dispatch paths receive the same restored factors.
     For tracked dispatch, the exact native tally gives the size of
     the encoded replay population and so the original catalog count.
     A scalar instance discharges the arithmetic equations. The
     production arguments meet the existing logical table bound's
     dimensions and cap premises. The native allocation contract and
     the untracked and fixed-radix wide compositions remain open.
     The extended tracked check passed in 17.27 user CPU seconds
     and 15.50 wall seconds. The standalone call and tracked arithmetic
     tests passed at the ordinary limits with both negative controls.
     An isolated off-by-one in the unread
     length failed the typed count-call law. The frozen ordinary suite
     at `699f3c7b` passed all 281 entries and both negative controls.
     The composed roof structural capacity regression also passed in
     162.60 user CPU seconds. Production code stayed at that revision.

295. Prove the two untracked cutoffs at the actual live prefix.
     The saturated cutoff bounds the entire restored rectangle. The
     unread-cell cutoff splits the open column at its fixed top slice.
     Its measured holes equal the paid prefix charge plus the new
     debit, and untouched columns contribute their own measured holes.
     The existing whole-board gate then proves that every restoration
     meets the original catalog cap whenever production skips tracking.
     The exact unrestricted row transfer and residue tally remain open.
     The extended check passed in 15.90 user CPU seconds and 13.74 wall
     seconds. The ordinary prefix-charge and whole-board budget checks
     passed with both negative controls. In a scratch copy, forcing the
     dispatch predicate to skip all tracking failed the live cutoff
     proof. Production code stayed unchanged.

296. Count the physical row choices in each untracked coefficient bin.
     A weighted Pascal identity reduces the diagonal sum to binary
     branching, then identifies both with the explicit physical word
     enumeration. The actual coefficient loop applies that identity
     to the two distinguished cell choices and the started-history
     row gate. At valid catalog moduli the bin test is exact remainder
     equality. The weighted Pascal, physical coefficient, and existing
     untracked arithmetic checks passed in 17.95 user CPU seconds
     combined with both standard negative controls. An isolated
     mutation that omitted the first-column one from the physical
     score failed the coefficient proof. Production code stayed
     unchanged. Convolution and the leading-empty history still need
     to compose with the complete physical population.

297. Compose the unrestricted physical row update.
     For moduli one, two, and four, the actual scalar convolution equals
     the sum of rotated row weights multiplied by prior residue counts.
     The rotation selects exactly the physical cell counts whose
     addition gives the destination remainder. Substituting the physical
     coefficient law gives the production update from its effective
     source, including the optional leading-empty history at zero.
     The composed check passed in 19.38 user CPU seconds and 17.04 wall
     seconds. A scratch mutation routing the modulus-two lane one as
     lane zero failed the convolution law. The input-history invariant
     across the complete scan remains open. Production code stayed
     unchanged.

298. Project explicit row histories through the initialized untracked scan.
     The reference keeps physical row words in the supported residue
     bins. Each selected row extends every prior history once. The
     separate leading flag contributes one zero layout in residue zero.
     Taking lengths commutes with the complete scalar update and with
     final selection after the scan. The extended check passed in 15.89
     user CPU seconds and 13.95 wall seconds. The ordinary physical row
     check and both negative controls passed. A scratch mutation
     dropping the leading layout failed the projection proof.
     The reference membership and multiplicity bridge to the catalog
     remains open. Runtime source stayed unchanged.

299. Connect the live untracked dispatch to its physical history tally.
     The actual nonempty native call uses the typed prefix splitter,
     restored masks, and destination residue. When its cutoff disables
     hole tracking, exact lift, addition and scaling reduce the output
     to the checked scalar scan and its explicit history count. The
     scalar specialization discharges these operations. The composed
     check passed in 17.42 user CPU seconds and 15.42 wall seconds.
     The ordinary arithmetic check and both negative controls passed.
     A scratch mutation fixing the history readout to residue zero
     failed at the untracked count bridge. Catalog language and exact
     multiplicity for the new physical list remain open.

300. Prove exact layout occurrences across an unrestricted row update.
     Selecting a wanted row extends each matching predecessor copy
     once exactly when the row is admitted. The existing physical word
     enumeration gives one copy of the wanted suffix. The destination
     law uses the true new residue and reduces to one source lane when
     the predecessor copies are located there. Restoring the separate
     leading history adds one copy for the all-zero layout in lane
     zero. The extended check passed in 16.38 user CPU seconds and
     17.05 wall seconds. The ordinary physical and arithmetic checks
     and both negative controls passed. An isolated mutation bypassing
     the row gate failed at the destination occurrence law. The older
     tracked occurrence module reports six unresolved imports as a
     standalone entry at both the baseline and this revision. Its
     composed import closure checks in the new target. The whole-scan
     occurrence induction and catalog admission comparison remain open.

301. Verify complete unrestricted occurrences by single-path replay.
     A wanted layout is either rejected, still leading and all zero,
     or started at one exact residue. A zero continuation and a start
     are disjoint. The effective input has one occurrence precisely
     when replay is live. The row transition puts a started occurrence
     in its exact destination and keeps a leading occurrence outside
     the bins. Induction over the initialized scan gives exactly one
     copy for each layout accepted at the requested residue and zero
     otherwise. The composed check passed in 16.49 user CPU seconds
     and 15.58 wall seconds. The ordinary physical and arithmetic
     checks and both negative controls passed. A scratch replay that
     read the mask one row too high failed the induction. Catalog
     admission and suffix transport remain open.

302. Relate an unrestricted replay step to the tracked physical gate.
     The row predicate splits into its started case and a zero choice
     with no occupied cells above. Exact zero-word comparison agrees
     with the physical cell count. On a live replay whose leading flag
     agrees with above-row occupancy, the step accepts exactly the
     shared fixed-cell and geometric gate. The composed check passed
     in 16.33 user CPU seconds and 14.70 wall seconds. The ordinary
     row check and both negative controls passed. A scratch mutation
     clearing the above-row occupancy failed the geometry law. The
     whole-board phase alignment, residue and suffix bridge remain
     open. Runtime source stayed unchanged.

303. Match unrestricted replay to whole-board geometry and residue.
     The leading phase agrees with physical occupancy through every
     aligned row. Under that invariant the whole replay accepts exactly
     the existing board row predicate and fixed-cell masks. A separate
     cell-count induction verifies the physical pending remainder and
     zero population in the leading phase. The filtered vote combines
     all three conditions. The composed check passed in 17.64 user CPU
     seconds and 17.50 wall seconds. The ordinary row checks and both
     negative controls passed. A scratch mutation ignoring completed
     columns failed the phase proof. Applying the actual live-prefix
     alignment and hole cutoff, then transporting occurrences to the
     unread word, remain open at this stage.

304. Compare unrestricted history occurrences with live catalog leaves.
     For every unread suffix at a valid nonempty live prefix, its
     restored physical layout occurs exactly once when the catalog
     accepts the suffix and zero times otherwise. The proof uses the
     actual untracked dispatch and its hole cutoff. It aligns the
     supplied prefix masks and relates the physical row and residue
     test to the original leaf. The extended check passed in 16.63
     user CPU seconds and 15.04 wall seconds. Both focused ordinary
     entries and the two negative controls passed. Inverting the first
     unread bit failed the catalog occurrence law. Transport of all
     emitted histories to unread suffixes and aggregate count equality
     remain open.

305. Check exact depth and fixed-cell support of unrestricted histories.
     Each generated row extends a layout of the previous depth and
     passes its first-column mask. The separate leading-empty layout
     obeys the same invariant before bin-zero restoration. The scan
     carries the invariant through every row and through readout of
     any residue. The extended check passed in 17.32 user CPU seconds
     and 16.17 wall seconds. Both focused ordinary entries and both
     negative controls passed. A scratch law requesting an extra row
     failed at the statement's proof. Encoding and stripping these
     supported layouts still need to be related to the catalog count.

306. Transport unrestricted histories to packed unread suffixes.
     Encoding the full-height layouts preserves the multiplicity of
     each decoded word. The live mask proof gives the observed top
     slice in every packed word. Stripping that slice preserves the
     complete population's length. The extended check passed in
     19.65 user CPU seconds and 19.01 wall seconds. Both focused
     ordinary entries and both negative controls passed. A scratch
     law that counted only the decoded zero word failed at the
     occurrence proof. The catalog subtree count composition is next.

307. Prove the aggregate catalog count for the actual untracked dispatch.
     Split any unread word into the open column and following
     columns, restore its saved top cells, and transport multiplicity
     through encoding to the original leaf. The exact suffix counts
     sum to the original catalog subtree. Length preservation and the
     checked row counter give the actual native value at every valid
     typed nonempty live prefix where hole tracking is disabled. The
     scalar proof supplies its arithmetic. The generic result uses
     exact addition, free scaling and lifting. The extended check
     passed in 20.59 user CPU seconds and 20.05 wall seconds. Both
     focused ordinary entries and both negative controls passed.
     Clearing the saved word prefix in the scalar contract failed at
     the scalar law. Fixed-radix specialization and canonical output
     bounds remain open.

308. Prove per-lane closure for the unrestricted scan.
     The actual modulus-one, modulus-two and four-lane convolution
     preserves a per-value predicate under closed addition and
     scaling at admissible coefficients. The scan carries the
     predicate through every active lane, the possible leading-empty
     addition, and the selected output. This gives the transfer needed
     for normalized wide digits once the production operations
     discharge the premises. The focused check and both negative
     controls passed, and a scratch mutation selecting the next
     residue failed at the output proof. Direct fixed-radix
     specialization still hits the checker stack limit.

309. Normalize the actual unrestricted wide row scan.
     The production add, scale, zero and one discharge the per-lane
     premises at catalog width. The proof carries the radix and weight
     ceiling as data with exact equality witnesses. Matching the
     conclusion through that same type lets the pinned checker finish
     without expanding the fixed constants. The standalone check used
     9.22 user CPU seconds and 7.34 wall seconds. Three focused ordinary
     entries and both standard negative controls passed. The
     production proof closure also rejected the wrong-residue mutant.
     Public dispatcher transport, numerical catalog equality and
     the fixed public limb budget remain to check.

310. Carry digit normalization through the live unrestricted dispatch.
     The actual count call equals the prefix counter, whose untracked
     branch equals the unrestricted scan on the same factors. The
     catalog column check establishes the suffix-width premise at
     every valid typed live prefix. The check used 16.80 user CPU
     seconds and 15.44 wall seconds. Both focused ordinary entries
     and both standard negative controls passed. A scratch mutation
     flipped the required dispatch branch and failed at the dispatch
     law. The outer wide codec thresholds, numerical equality, and
     fixed limb budget remain separate.

311. Prove exact catalog values for the unrestricted wide call.
     The arithmetic proof takes exact addition and scaling and the
     two actual seeds. It carries the radix as checked proof data.
     The resulting native scan equals the scalar scan in value, and
     the shared live dispatch equation connects both to the scalar
     catalog correspondence. The extended check used 16.63 user CPU
     seconds and 15.38 wall seconds. Three focused ordinary entries
     and both negative controls passed. The checker rejected a
     scratch mutation observing the next output lane. Public codec
     branch selection and canonical limb bounds remain separate.

312. Bound canonical wide weights and check the public long dispatch.
     A counted binary tree has at most one entry per suffix word.
     The resulting power bound combines exact value and normalized
     digits into the public eleven-limb certificate through 291
     unread bits. Beyond the 47-bit scalar threshold, the actual
     public count selects that kernel, so the public law covers
     unrestricted suffixes of 48 through 291 bits. The extended
     check used 17.72 user CPU seconds and 16.55 wall seconds.
     Three focused ordinary entries and both negative controls
     passed. Changing the dispatcher cutoff to 46 failed at the
     public-call proof. The scalar lift and the larger catalog
     capacity bound remain open.

313. Certify the public scalar lift and combine the arithmetic branches.
     A scalar below the radix squared lifts exactly in at most two
     canonical digits. The binary suffix bound supplies that premise
     at the 47-bit threshold. The count dispatcher accepts the scalar
     radix as a parameter and the public wrapper supplies the same
     configured factors. The combined law covers 5 through 291 unread
     bits at valid live prefixes that skip hole tracking. The
     extended check used 17.15 user CPU seconds and 15.27 wall seconds.
     The focused codec checks and both negative controls passed.
     Replacing the scalar count with zero failed at the route proof.
     The four-bit shortcut retains its residual-tree certificate.
     Catalog transport for that shortcut and the full catalog limb
     bound remain open.

     The CPU-only A/B/B/A pair matched all native outputs. The 512-query
     fixture used 0.22 user CPU seconds in every run. On the standard
     20×10 fixture, the baseline used 0.26 seconds twice and the candidate
     used 0.29 and 0.26 seconds. Peak process footprint increased by
     16 KiB in the paired runs. Build output size was 392,440 bytes on
     both sides. The remaining native fixtures also matched, including
     378 zero-hole configurations and 32,770 wide products.
     Logs are in `../artifacts/codec/scalar-lift-abba.AekKMU/`.

314. Connect the short and rejected counts to the original catalog.
     A typed prefix has exactly the full board width when joined to
     its unread bits. The chronological prefix leads to the same
     cursor and subtree in the executable and the catalog reference.
     The public shortcut agrees with that subtree for zero through four
     unread bits, and a rejected cursor has exact canonical zero weight
     at every suffix length. The combined live law now covers all
     three dispatch branches through 291 bits when hole tracking is
     skipped. The composed check used 18.03 CPU seconds and 15.04 wall
     seconds. Scratch changes that erased the saved prefix or returned
     zero for every short suffix failed checking. The native wide
     fixtures passed, and the exhaustive roof suffix fixture found
     2,036 retained boards with zero failures. All 288 routine entries,
     the proof index and both standard negative controls passed.
     Independent kernel verification was skipped. The full catalog
     limb bound and tracked public weights remain open.

315. Verify the array capacity used by the tracked prefix counter.
     Shifting a native word right reduces a power-of-two range test
     by the same number of bits. The actual log search uses that
     relation at each step. A request for at most 65,536 slots yields
     a depth of at most 16 with room for the whole request, including
     capacities at powers of two. The tracked branch supplies the
     size bound from its restored dimensions, modulus and hole
     cutoff. Its scalar count now equals the original catalog count
     at every valid typed live prefix where hole tracking is enabled,
     with the allocation proved internally. The composed check took
     18.09 CPU seconds and 19.40 wall seconds. The checker rejected a
     scratch change that sized the array from capacity minus two.
     All 289 routine checks, the proof index and both standard
     negative controls passed across four CPU batches. The scalar
     and wide native row-sweep fixtures passed. Independent kernel
     verification was skipped.

316. Verify both hole-tracking cases of the public scalar dispatch.
     For any valid typed live prefix with 5 through 47 unread bits,
     the actual tracking test picks the corresponding exact scalar
     count proof. The shared lift checks that this count fits in two
     canonical radix digits and represents the original catalog subtree.
     The composed check took 20.23 CPU seconds and 21.57 wall seconds.
     All 289 routine checks, the proof index and both standard negative
     controls passed in four CPU batches. Returning zero on the scalar
     branch failed the dispatch proof. Independent kernel verification
     was skipped.

     A separate CPU-only trial compared sharing the existing wide
     scaler across both tracking routes. Four interleaved samples
     per revision used the 10×20 two-hole and 85-hole keys, at one
     interior ID and the last ID. Every capacity, decoded board and
     re-encoded ID matched. Median retired instructions rose by
     0.149–0.174% at two holes and 0.079–0.080% at 85 holes.
     Median peak footprint matched in all four workloads. At 85 holes
     the interior query took 5.25 versus 5.26 user CPU seconds and
     the last-ID query took 6.81 versus 6.89. This candidate remains
     an experiment while specialization of the tracked wide arithmetic
     exceeds the Bend checker's stack. Receipts are in
     `../artifacts/codec/tracked-wide-shared-scale.su2mm6/`.

317. Check the public scalar count at every fitting chronological prefix.
     A positive unread length gives a checked decomposition into whole
     columns, an open column and unread columns. The reconstruction
     preserves the catalog key, the ordered bits and the remaining length.
     The public count law uses that decomposition for 5 through 47 bits
     and the existing shortcut for 0 through 4 bits. It supplies the same
     canonical catalog weight at live, terminal and rejected prefixes.
     The composed check took 20.00 CPU seconds and 20.69 wall seconds.
     All 290 routine checks, the proof index and both standard negative
     controls passed in four CPU batches. Removing the bit-list equality
     from the transport failed the proof. Independent kernel
     verification was skipped.

318. Identify the exact catalog subtree after replaying a raw prefix.
     For every valid key and fitting chronological prefix, the
     residual subtree at the native replay cursor equals the original
     counted catalog subtree. This matches both branches and every
     leaf. The count law now takes the mass of this same tree. Bend
     checked the route and the raw-prefix entries and rejected a
     scratch mutation that substituted the empty prefix for the input.
     The public scalar prefix check passed. All 290 routine entries,
     the proof index and both standard negative controls passed in
     four CPU batches. Independent kernel verification was skipped.
     Supplying native rank and select with canonical weights
     throughout the tracked wide route remains open.

319. Verify native rank and select from fitting scalar suffixes.
     The query walk passes the radix directly to its counter and
     digit arithmetic. Checked replay of an appended bit gives the
     same child cursor as the walk and preserves the prefix width.
     The scalar count law then proves every child interval. For
     every valid key and fitting chronological prefix with at most
     47 unread bits, native rank gives the reference numeric rank,
     and native select gives the reference outcome for any canonical
     index. The runtime entry uses the same walk and configured
     radix. The tracked wide weights and filtered public composition
     remain open.

     The focused check, proof index, and native scalar and wide
     suites passed. All 290 routine entries and both standard
     negative controls passed in four CPU batches. Bend rejected
     substituting the one-child weight for the zero-child interval
     split. Independent kernel verification was skipped.

     CPU-only A/B/B/A used one thread, the 10×20 two-hole and 85-hole
     keys, and an interior and last ID for each. All capacities, IDs
     and decoded boards matched. Median retired instructions differed
     by at most 0.03% on the four workloads. Median peak footprint
     was 16 KiB lower in each pair. At 85 holes the interior and last
     queries used 5.74 versus 5.69 and 7.48 versus 7.52 user CPU
     seconds, respectively. Receipts are in
     `../artifacts/codec/prefix-ready-cpu.yhmHja/`.

320. Prove both native codec round trips at fitting scalar suffixes.
     Native rank preserves digit normalization. The exact subtree
     capacity bounds every returned ID and narrows its proof to the
     public eleven digits. The native decoder then recovers the
     original word. In the other direction the selected word's
     numeric rank is the original index, and canonical digit
     uniqueness gives equality of the encoded IDs. The round-trip
     argument is reusable for any suffix with checked interval
     weights and leaves. The public instances cover up to 47 unread
     bits. The focused check and proof index passed. Bend rejected a
     mutation that replaced the recovered ID by zero. All 290 routine
     entries and both negative controls passed. Two entries reached
     their routine CPU limits during concurrent arithmetic experiments
     and passed in the resumed checks at the same limits. Independent
     kernel verification was skipped.

321. Prove the native digit bound at the full catalog width.
     The configured dimensions bound every fitting suffix by 392
     bits. Its counted table contains at most one entry per binary
     word. The configured radix is at least 2^36, so eleven digits
     cover the complete bound. Every normalized representation of
     the exact structural prefix count now fits the native digit
     limit. This discharges the size premise for wider prefixes
     once their exactness and normalization are established.

     The standalone Bend check passed in 36.29 user CPU seconds
     with 6.72 GiB maximum RSS. It uses the extended check budget
     and runs separately from routine batches. The round-trip
     change's 290 routine checks passed before adding this
     standalone entry. Independent kernel verification was skipped.

322. Certify unrestricted public weights at every catalog width.
     The full digit bound now applies directly to the executable
     wide count when the live dispatcher skips hole tracking. The
     raw-prefix law reconstructs the same tracking decision from the
     reached cursor, then applies the checked arithmetic and the full
     digit bound. The law covers all fitting chronological prefixes
     through 392 unread bits when that gate is disabled, including
     terminal and rejected cases. The tracked wide route remains open.

     The pinned composed check passed with 41.42 user CPU seconds,
     33.83 wall seconds, and 5.96 GiB maximum RSS. Bend rejected
     inverting the reconstructed tracking gate. The proof index,
     all 290 routine entries, and both negative controls passed.
     Independent kernel verification was skipped.

323. Verify digit normalization through the native tracked sweep.
     The scan, grouped factor loops and final tally preserve a
     pointwise invariant. Its arithmetic witnesses carry the radix
     as a value, which lets the checker verify the scan while keeping
     the large radix symbolic. The tracked count uses the shared
     wide multiplier. Every tracked factor is at most 1,716, so it
     uses the direct multiplication path. The production law checks
     normalization through the actual tracked dispatch at each valid
     typed live prefix. Exact numerical correspondence on that path
     remains open.

     The focused normalization check, native wide fixtures and the
     existing unrestricted-wide and scalar-prefix compositions passed.
     Bend rejected a scratch mutation reducing the coefficient bound
     to 1,715. A/B/B/A measured the 10×20 two-hole and 85-hole keys at
     interior and last IDs on one CPU thread. Every capacity, decoded
     board and re-encoded ID matched. Median retired instructions
     increased by 0.07–0.18%, with matching median peak footprints.
     At 85 holes the interior and last queries used 5.255 versus
     5.225 and 6.765 versus 6.830 user CPU seconds respectively.
     Receipts are in `../artifacts/codec/shared-tracked-normal.Ke5pQ0/`.
     All 290 routine entries, both standard negative controls, and
     the proof index passed. Independent kernel verification was skipped.

324. Prove the exact catalog value of the native tracked count.
     The existing coefficient argument now takes an observation context
     as data. The scalar proof uses a unit context. The production digit
     proof supplies the configured radix as a value and reuses exact
     addition, scaling, zero testing and the two initial coefficients.
     When the actual dispatcher tracks holes at a valid typed live
     prefix, the digits represent the original catalog subtree count.
     This change affects proof code only.

     The focused tracked value, tracked allocation, scalar and
     unrestricted wide prefix checks passed. A scratch proof that
     replaced the unit seed with zero failed at the seed obligation.
     The unrestricted full-width check passed a repeat at its existing
     limit in 45.22 user CPU seconds. A scratch assembly of exact
     weights at all raw prefixes still hits the pinned checker's stack
     limit. The tracked canonical budget and public composition remain
     to check together.
     All 290 routine entries, the proof index, and both standard
     negative controls passed, including retries at the same limits
     for two roof checks. Independent kernel verification was skipped.

325. Certify structural weights and round trips at full catalog width.
     The native tracked count supplies the exact canonical eleven-digit
     weight at every typed live tracked prefix. A single wide prefix
     decomposition transports both native count routes to chronological
     prefixes. The public count agrees with the catalog at every fitting
     prefix, including the shortcut, scalar, wide, and rejected cases.
     The native structural rank and select proofs now use these weights
     at every descendant. Both round trips hold at every fitting suffix
     without the former 47-bit restriction.

     The pinned public-weight check passed in 42.98 user CPU seconds,
     with 7.87 GiB maximum RSS for the check. The full suffix walks,
     guarded unrestricted result, tracked weight, and catalog digit
     budget passed their focused targets. All 290 routine entries, the
     proof index, and both standard negative controls passed. Bend
     rejected a scratch mutation returning zero from the scalar count
     dispatch. Independent kernel verification remains open. The
     compile-plan connection, public ID guard, and filtered wrappers
     remain to compose.

326. Check the compiled two-cap capacities and the public ID guard.
     Compiling starts from the structural empty-prefix cursor and stores
     its exact canonical count. The counted two-cap and mixed compilers
     subtract their native exclusion counts from that value. Bend checks
     the resulting eleven-digit capacity against the retained reference
     count for every 10×20 carrier with at least two allowed holes. The
     explicit radix and lazy exclusion count keep symbolic arithmetic
     separate from the large closed count terms during verification.
     The structural and filtered decoders share a bounds check that
     accepts exactly canonical digits with value below the certified
     capacity. The native filtered rank and select compositions remain
     open.

     All 291 routine checks, the proof index, and both standard negative
     controls passed, including a final recheck of the 28 dependent
     entries. Bend rejected removing the exclusion subtraction and
     allowing equality at the decoder's upper bound. Native tests on
     the public compile entry points rejected malformed IDs and
     round-tripped boundary and near-exclusion IDs in all three formats.
     The focused compiled-capacity and structural round-trip checks
     passed. Independent kernel verification remains open.

     On one CPU thread with GPU disabled, four A/B/B/A groups each
     round-tripped 36 boards per run. The groups measured structural
     spaced, counted-family spaced, counted-family nearby, and mixed
     split-nearby queries. The median instruction changes ranged from
     -0.021% to +0.001%. Median peak footprint matched across all
     groups. The median build times were 3–4 ms, with encode and
     decode timings in the receipts. The measured capacities stayed
     at 13,122,489,671,317,846 structurally, 13,114,606,069,477,774
     for the counted family, and 13,106,722,467,637,702 for the mixed
     family. Both filtered capacities still require 54 bits.
     See `../artifacts/codec/cap-plan-326.zCYigD/final-summary.log`.

327. Check the public counted and mixed decoders.
     The compiled plan retains the exact root exclusion count for
     both query paths. The checked decoder uses that count, the
     production structural prefix weights, and the capacity guard.
     At every applicable 10×20 key, it returns the retained reference
     word for each canonical in-range ID and rejects every other ID.
     The public entry specializes the proved decoder to the configured
     radix. Public filtered rank and both native round trips still
     need composition.

     `make verify-cap-decode` passed in 46.98 user CPU seconds,
     43.35 wall seconds, and 7.98 GiB maximum RSS. The pinned checker
     rejected bypassing the decoder guard. All 291 routine entries,
     the proof index, and both standard negative controls passed.
     The roof full-bin check passed a repeat at the same CPU limit.
     The original, mixed, and audited native controls passed at the
     same capacities. The independent kernel verdict requires the
     unavailable Lean 4.34.0.

     Single-thread, CPU-only A/B/B/A batches round-tripped 36 boards
     per process in the spaced structural, near-exclusion counted
     and near-split mixed workloads. Median retired instructions
     rose by 0.073–0.079% and median peak footprint matched at
     1,540,480 bytes. Median plan build stayed within 3–4 ms.
     Timing and resource receipts are in
     `../artifacts/codec/cap-decode/final-summary.log`.

328. Check public encoding and both native inverses.
     The counted and mixed encoders reject exactly the words omitted
     by their retained references. A successful result is the exact
     retained rank in canonical digits within the eleven-digit bound.
     The native offset agrees with the counted exclusion tree, is
     bounded by its total, and is covered by the structural rank.
     Both encode/decode compositions now recover the original board
     or the original canonical digit sequence. The public wrappers
     specialize these laws to the configured radix.

     `make verify-cap-encode` passed in 47.71 user CPU seconds,
     55.43 wall seconds, and 7.19 GiB maximum RSS. The pinned
     checker rejected omitting the rank correction. All 292 routine
     entries, the proof index, both standard negative controls and
     the three native codec controls passed. Two unchanged roof
     entries reached their CPU limits in the batch and passed on
     reruns at the original limits. Independent kernel checking
     requires the unavailable Lean 4.34.0.

     The three one-thread CPU-only A/B/B/A workloads each round-tripped
     36 boards per process. Median retired instructions changed by
     -0.037% to +0.065%. The median peak footprint rose by 16 KiB.
     Timing varied with other active local work. See the matched
     build, encoding, decoding and footprint receipts in
     `../artifacts/codec/cap-encode/benchmark-summary.log`.

329. Verify and expose grouped adaptive roof correction.
     Common receipt proofs now serve both scanners. The charged
     scanner's exact masked count and normalized digits supply the
     checked seven-row correction. For each fitting full-height
     prefix, every exact result has the canonical value of the common
     physical count model. The opt-in adaptive entry switches only
     the large-product and deferred intermediate routes. Tiny and
     completed intermediate queries keep their ordinary receipts.

     The focused dispatch proof passed at the routine limit. Bend
     rejected forcing the plain scanner in the large-product case.
     The composed charged proof reached its former 330 CPU second
     limit. It passed in 374.40 user CPU seconds, 405.02 wall seconds,
     and 5.52 GiB maximum RSS under the standalone 600 CPU / 750 wall
     budget. The shared plain correction proof passed its existing
     gate in 269.39 user CPU seconds. All 293 routine entries, the proof
     index and both negative controls passed, including two roof checks
     that passed on retry at their original budgets. Native controls
     passed direct, merge, correction, missing-option, fuel and overlength
     cases. The exhaustive reference checked all 16,384 suffixes with
     zero disagreements. Independent kernel verification remains open.

     CPU-only A/B/B/A used one thread and the 10×20 85-hole key.
     Exact counts matched. The dense runs returned the same IDs
     in order and decoded each back to its input board.

     | Workload | Plain user CPU | Grouped user CPU | Peak RSS plain / grouped |
     | --- | ---: | ---: | ---: |
     | Count, three fixed columns | 13.66 s | 4.875 s | 68.94 / 69.27 MiB |
     | Count, six fixed columns | 1.07 s | 0.355 s | 21.70 / 21.70 MiB |
     | Two round trips, six fixed columns | 19.07 s | 8.85 s | 22.16 / 22.16 MiB |
     | Six round trips, seven fixed columns | 6.165 s | 5.065 s | 18.40 / 18.37 MiB |

     At six fixed columns, median setup, encode and decode wall
     times were 1.096, 10.292 and 10.314 s for the plain route and
     0.472, 4.715 and 4.790 s for grouped correction. Other local
     proof checks ran during the benchmark. These are focused
     suffix queries. Full-board query throughput still needs
     measurement. Sources and receipts are under
     `../artifacts/codec/roof-charged-route/`.

330. Reuse exact roof splits across several hinted board paths.
     Opening creates an empty cache over the ordinary dense plan.
     Each successful hint installs its path using the same split
     receipts and retains both previously prepared and cold branches.
     Bend checks readiness after opening and warming and exact equality
     of the public encoder and decoder with the corresponding ordinary
     operations for every admissible cache. This includes canonical digit
     guards and unchanged IDs. Scratch mutations attaching a prepared
     child to the wrong branch and changing the invalid-ID outcome both
     failed checking. All 295 routine entries passed across the manifest
     and parallel batches. The proof index, both standard negative
     controls, and `make codec-roof-memo` also passed. The independent
     kernel still requires the unavailable Lean 4.34.0.

     CPU-only A/B/B/A used one thread and the 10×20, 85-hole key
     with six columns fixed. Two hints share the first three suffix
     columns. The three-board batch queries both hinted boards and a
     third board whose path takes an unprepared branch. All twelve
     round trips returned the same three IDs in order across runs.
     Both modes rejected the capacity endpoint and a noncanonical ID.
     The cold batches used 13.49–13.65 user CPU seconds. The warm
     batches, including setup and both hints, used 2.55–2.61 seconds.
     Peak RSS was 22.25 MiB in all four runs. Warming took 2.14–2.23
     wall seconds and all subsequent query batches were below the
     timer's millisecond resolution. Logs are in
     `../artifacts/codec/roof-memo/`.

     A separate native 200-bit `Dense.focus_with` run using the
     adaptive grouped backend started with no precomputed root
     receipt. It reproduced the exact retained capacity from pass
     96 in 551.95 user CPU seconds and 554.04 wall seconds with
     199.70 MiB peak RSS. This measures actual whole-board plan
     setup, including structural capacity. Query throughput outside
     the leading interval remains open. The cache proof is about
     equality to the ordinary walk and does not discharge that walk's
     outstanding adaptive count premises.

331. Combine coefficient scaling, shifting and capping in a single
     traversal on the grouped roof path. Bins above the cap skip
     multiplication and a unit charge uses the ordinary emitter.
     Bend checks that the actual metered update returns precisely
     the scale-then-shift result for both intermediate layers and
     terminal histograms. The existing bucket, support, span and
     digit proofs use this equality. A mutation that kept an
     over-cap bin failed checking. The composed charged correction
     check passed in 369.41 user CPU seconds, 410.35 wall seconds
     and 4.66 GiB maximum RSS under the existing standalone budget.
     All 180 affected routine entries passed, giving 297 passing
     entries together with the verified unaffected entries. The
     proof index, standard negative controls and native memo
     comparison passed. Independent kernel verification remains open.

     A/B/B/A used the same 10×20, 85-hole key, one CPU thread and
     GPU disabled. The three-fixed-column count returned the same
     exact count and retired 9.06% fewer instructions. Three cold
     round trips with six fixed columns used the same IDs and
     retired 7.57% fewer instructions. Peak RSS changed by at most
     32 KiB. A CPU-only native exhaustive control checked all
     16,384 suffixes, with 2,036 retained words and zero
     disagreements. A separate prototype that removed three
     lazy merge branches reduced instructions by only 0.04%
     and stayed in scratch.

     A one-thread full-board round trip using the prior grouped
     emitter and the precomputed root count reached its 1,200 CPU
     second limit. It produced no flushed result. Peak RSS was 196
     MiB. The test board begins outside the leading interval.
     A follow-up with the fused emitter logs the encode and decode
     stages separately. These runs measure query cost after setup.
     A separate fused full-root build reproduced the capacity in
     pass 330. It retired 3.77% fewer instructions, used 598.47
     user CPU seconds and 662.29 wall seconds, and peaked at
     199.59 MiB RSS. The earlier build used 551.95 user CPU seconds.
     The two executions used different scheduling priorities and
     shared the host with different workloads. A subsequent pair
     held priority, thread count and the expected capacity fixed.
     The baseline and fused runs used 567.57 and 579.78 user CPU
     seconds, respectively. The fused route retired 3.83% fewer
     instructions. Other local jobs varied between runs. Both
     comparisons showed less instruction work and longer elapsed time.
     Receipts are under `../artifacts/codec/roof-memo/` and
     `../artifacts/codec/roof-memo/shift-trial/`.

332. Encode roof IDs without building a root exclusion count. Only a
     one bit skips a preceding zero interval. The route counts those
     intervals and checks admission at the complete word. Bend proves
     the exact retained reference rank from canonical receipts on that
     path, then bounds successful public IDs by eleven digits using
     the retained reference capacity. Mutations that lost the
     accumulated offset on a zero bit or admitted an excluded leaf
     failed checking. Both new routine entries passed and the 297
     previously checked entries' source is unchanged. The proof index,
     standard negative controls and `make codec-roof-rank` passed.
     The independent kernel still requires the unavailable Lean 4.34.0.

     A/B/B/A used the grouped counter, one CPU thread and GPU off for
     three cold encodes with six fixed columns at the 10×20, 85-hole
     key. The two routes returned identical IDs. Ordinary setup took
     352–408 ms and sparse setup rounded to zero in this fixture.
     Ordinary runs used 6.53–6.92 user CPU seconds and sparse runs
     used 3.48–3.61 seconds, including setup. The sparse route retired
     47.36% fewer instructions and peak RSS fell from 22.16 to 20.83 MiB.
     The control encoded an empty full board at zero fuel, rejected
     an excluded board and an invalid prefix length, and preserved a
     counter deferral. Receipts are under
     `../artifacts/codec/roof-sparse-rank/`.

333. Decode from zero intervals without a counted root. At each fork
     the new decoder queries just the structural and removed counts
     needed to choose its next branch. On a zero branch with no
     exclusions, it finishes with structural selection. It checks
     both leaf admission and that the remaining rank is zero. Bend
     proves reference selection for all canonical IDs under exact
     zero-interval and leaf receipts, early rejection for malformed
     IDs, and both inverse laws with the sparse encoder under the
     shared counted reference. Mutations accepting a nonzero leaf
     rank or changing the malformed-ID result failed checking.
     Both new routine entries, the proof index, both standard
     negative controls and `make codec-roof-select` passed. Sources
     for the 299 earlier routine entries are unchanged. Independent
     kernel verification remains open.

     Both native decoders recovered the same three words from sparse
     IDs at the 10×20, 85-hole key with six columns fixed. All
     ordinary and sparse runs used one CPU thread and GPU off.
     Ordinary plan setup took 529–559 ms and sparse setup rounded
     to zero. The matched processes, including the common generation
     of input IDs, retired about 3.75% fewer instructions. Decode wall
     times overlapped and varied with other local work. The controls
     rejected the capacity endpoint and a malformed ID, returned
     unsupported for a bad prefix, and preserved deferral.
     Receipts are under `../artifacts/codec/roof-sparse-select/`.

334. Test reusing the upper spectrum across two lower masks. The two
     prefixes fix 69 bits each and differ in one lower-band bit. The
     scratch build shares each upper geometry scan and weights its
     spectrum with two separately built lower tables. Both counts
     matched their independent native runs. A/B/B/A on one CPU thread
     with GPU off used 5.04–5.29 user CPU seconds independently and
     2.24–2.32 seconds with reuse. Both peaked at 54.20 MiB RSS. The
     shared run retired about half as many instructions.

     Bend checks that the shared upper-mask guard implies identical
     column option schedules for every pair of forced row masks. The
     shared leaf returns the same two receipts as the ordinary leaf
     calls once their schedules agree, including the zero when a
     lower table is unavailable. The whole correction recursion and
     its reuse across a rank path still need integration and proof.
     On the full-board benchmark word, 98 of the 100 skipped
     intervals permit the tall upper options and there are just 42
     distinct upper masks among those 98. This counts opportunities
     to reuse a spectrum. It does not measure full-board speedup.

     The staged ordinary 200-bit round trip, reusing the known root
     count, reached its 1,800 CPU second limit during encoding,
     before decoding started. Peak RSS was 195.8 MiB. A four-thread
     sparse prototype reached the same CPU limit during encoding
     after 873.51 wall seconds, using 404.77 MiB peak RSS. Its
     focused suffix test returned the same ID as the serial route
     and its numeric rank proof checked in scratch. The serial
     sparse full-board encode also stopped at its 1,800 CPU second
     limit. The spectrum experiment and its proofs are under
     `../artifacts/codec/roof-band-reuse/`.
     The full-board runs are under `../artifacts/codec/roof-memo/`
     and `../artifacts/codec/roof-sparse-rank/`.

335. Verify a reusable spectrum plan for the full row correction.
     Identical upper masks force equal native column options for
     every restriction and equal decisions about skipped penalties.
     Bend checks the complete normal, empty and full correction
     branches and the public prefix guards. Reading a plan returns
     the ordinary charged correction receipt for the target, with its
     own lower-table weights and the saved configuration and fuel.
     The proofs rejected ignoring required upper cells and dropping
     a full-row penalty. The cache is reusable across any number
     of fitting lower prefixes with the matching upper masks.

     The CPU-only A/B/B/A run counted three fitting prefixes at
     the 10×20, 85-hole key, including lengths 69 and 70. All four
     runs produced the same exact integers. Independent counting
     used 7.79–7.86 user CPU seconds and a prepared spectrum used
     2.13–2.15 seconds including setup. Each set of three reads
     took about 1 ms after preparing the tree. The prepared runs
     retired 66.6% fewer instructions and all runs peaked at
     54.23 MiB RSS. The controls rejected an upper mismatch and
     reproduced the low-fuel deferral. Both new routine entries,
     the proof index, both standard negative controls and
     `make codec-roof-spectrum` passed. The 301 earlier routine
     entries' source is unchanged. Independent kernel verification
     remains open. Logs are under `../artifacts/codec/roof-spectrum/`.

     Preparation enumerates the needed correction branches eagerly.
     It can evaluate more leaves when a scalar query would defer
     early. The current cold sparse-rank prototype reuses one
     compatible tree on the large-product adaptive route. Its
     full-board run is separately metered. Whole-path integration
     with the production adaptive counter remains open.

336. Reuse the upper spectrum in the native sparse encoder.
     The cache preserves the exact adaptive receipt and carries one
     plan scoped to the same hole cap and fuel. Encoding tries the
     cache on large-product queries for lower column bits, with the
     ordinary direct, intermediate and leaf routes retained. Bend
     checks both encoders agree on every result, including rejection
     and deferral. A scratch mutation losing the offset at a zero bit
     failed the rank induction.

     In single-thread CPU-only A/B/B/A trials at the 85-hole key,
     encoding three boards with six columns fixed took 2.00 user CPU
     seconds with reuse and 3.41–3.44 seconds ordinarily, with the
     same IDs. The measured instructions fell from 49.41–49.42
     billion to 29.45 billion and maximum RSS was about 20.94 MiB.
     A board with four fixed columns gave the same ID with both
     algorithms in 9.88–9.89 versus 20.02–21.04 user CPU seconds.
     Instructions fell from 229.65–229.68 billion to 118.83–118.85
     billion and maximum RSS was 48.7–49.0 MiB across the trials.
     The eight affected routine entries, proof index, both standard
     negatives and `make codec-roof-rank codec-roof-select` passed.
     The full serial routine run was still in progress. Independent
     kernel verification remains open. Logs are under
     `../artifacts/codec/roof-spectrum/`. Full-board cold throughput
     and whole retained-roof correspondence remain open.

337. Reuse the adaptive cache in sparse selection.
     Bend checks receipt equality at each branch and selection outcome
     equality for every key, prefix, ID and fuel. The decoder reuses the
     ordinary sparse routing, structural shortcut and leaf guard. A scratch
     mutation ignoring the leaf remainder failed the walk proof. The
     seven affected routine entries, proof index, both standard negatives
     and `make codec-roof-select` passed. Independent kernel verification
     remains open.

     On one CPU thread with GPU off, A/B/B/A decoder-only runs at 85
     holes recovered the same three six-fixed-column boards. Cached
     decoding used 4.33–4.42 user CPU seconds versus 6.36–6.41, with
     the same 21.52 MiB peak RSS. On one four-fixed-column board it used
     24.19–24.69 versus 47.42–48.84 seconds. Retired instructions fell
     from 519.53–519.63 billion to 269.10–269.12 billion. Peak RSS was
     49.05 MiB with reuse and 48.70 MiB ordinarily. The input IDs were
     taken from the matched native rank benchmark, so these times do
     not include encoding.

     The single-thread full-board sparse-rank prototype from pass 335
     completed on the 85-hole `sample(3)` board with no fixed prefix.
     Under a 1,800 CPU second cap it returned
     `154758076149510810708528089969390421616497532926455984645324`
     in 1,407.09 user CPU seconds and 1,424.83 wall seconds, with
     195.63 MiB peak RSS. The earlier ordinary sparse runs reached
     their 1,800 CPU second caps on the same board. A one-second
     stack sample during the cached run showed the merge-table scan,
     bin-list merges and runtime reference drops as hot operations.
     The full-board decode replay is separately metered. This is one
     completed full-board encoding, with cold latency still impractical.
     Receipts and the prototype source are under
     `../artifacts/codec/roof-spectrum/`.

     The full serial run finished with 303 passed entries. Its
     receipts and the final affected checks cover all 306 current
     entries, recorded in `final-manifest`. A scratch bin merge
     replaced three branch closures with an explicit comparison.
     It preserved all three corrected counts and retired about
     0.15% fewer instructions. The CPU intervals overlapped and
     peak RSS matched, so the candidate stayed outside production.
     See `../artifacts/codec/roof-spectrum/merge-branch/`.

338. Check the decomposition needed to rank by column.
     Bend checks that a prefix block's skipped mass plus its suffix
     rank reproduces the original rank. It also checks that lower bits
     only affect lexicographic order when the upper blocks agree.
     The ordinary check, proof index and standard negative controls
     passed. A scratch mutation letting the lower bits override a
     smaller upper block failed the comparison proof.

     A CPU-only A/B/B/A prototype with four fixed columns at 85 holes
     counted the next upper bytes below 223. Both methods returned
     `20326971310488150232163687362262328`. A single filtered schedule
     took 2.25–2.27 user CPU seconds, versus 10.83–11.21 for the seven
     separate prefix corrections. Retired instructions fell from about
     113.3 billion to 30.4–30.5 billion, and peak RSS rose from about
     48.4 to 54.1 MiB. The full-board trial with the grouped upper
     intervals started separately. The native range schedule and its
     composition with the physical prefix counter still need proofs.
     Receipts and scratch source are under
     `../artifacts/codec/roof-physical-343/`.

339. Partition the mass skipped by a whole block.
     The skipped mass ahead of any bit prefix is exactly the sum
     of the skipped removed and retained populations for an arbitrary
     structural rule and exclusion. The proof charges the same zero
     subtrees as ordinary rank and applies the existing subtraction
     partition at each one. The result lets a full encoder compute
     structural rank once and deduct one accumulated exclusion count.
     The ordinary check and proof-index validation passed. The native
     grouped counter must still supply that sum.

340. Compose successive skipped blocks for an absent target.
     The checked full-word law decomposes exact earlier mass at any
     split. It applies to the exclusion tree where a retained target
     has no accepted leaf. The native range differential also passed
     three upper-bound controls with seven fixed columns and a
     four-column comparison at 90 holes. The empty range at 16 was
     exactly zero. The checks exercised upper bounds 17, 128, 223 and
     255 for nonempty ranges at the two measured hole caps. The source
     and receipts are in `../artifacts/codec/roof-physical-343/`.
     The grouped full-board prototype completed the 85-hole
     `sample(3)` encode from an empty prefix. It returned the same ID
     as pass 337 in 802.39 user CPU seconds and 836.91 wall seconds.
     The previous one-plan encode used 1,407.09 user CPU seconds and
     1,424.83 wall seconds. Peak RSS changed from 195.63 to 199.38 MiB
     and retired instructions fell from 10.99 to 5.84 trillion.
     This run includes native structural rank and the exact leaf
     acceptance check, with no counted root setup. CPU was 43.0%
     lower on this board. Pass 343 records the completed replay.
     The runtime remains a prototype pending the physical range proof,
     and cold latency still exceeds practical codec throughput.

341. Expose the single-column upper range counter and check its options.
     For every requested byte, Bend proves the selected column retains
     its original number of copies below the exclusive bound and zero
     copies otherwise. All other option lists are unchanged. The native
     entry uses this filter for every row-correction restriction.
     The checker rejected changing the exclusive bound to inclusive.
     The new routine entry, affected example, proof index, standard
     negative controls and native spectrum suite passed. The native
     controls reproduce both measured hole-cap counts and check empty,
     deferred, out-of-range column and overlength-prefix results.
     The physical population proof for the filtered scan remains open.

342. Partition weighted roof mass and preserve the range scan's guards.
     Bend checks additivity for any split of a selected column's option
     list, including arbitrary earlier columns and the rest of the
     schedule. The strict range and its complement sum exactly to the
     original weighted mass. Range narrowing commutes with forced rows,
     preserves the scheduler's hole and option bounds, and cannot revive
     an empty column. Prefix conflicts return exact zero in the native
     range leaf. The seven-row native correction is checked conditional
     on canonical leaf receipts for the narrowed population. The routine
     entries, proof index and standard negative controls passed. The
     range leaf's native weighted value and canonical digits still need
     composition.

343. Replay the cold full-board ID.
     The one-thread CPU-only decoder recovered all 200 bits of the
     original 85-hole board from pass 337 with the empty prefix.
     The `round_trip=1` receipt took 2,495.56 user CPU seconds and
     2,589.04 wall seconds. Maximum RSS was 195.64 MiB. The grouped
     encoder produced exactly the same ID in pass 340. These two
     independently run native paths complete a cold round trip on one
     board. Full-board query latency remains impractical.
     See `../artifacts/codec/roof-spectrum/full-decode.log` and
     `FullDecode.bend` in that artifact directory.

344. Compose native charged correction with the physical cardinality.
     Bend now checks the configured receipt against the exact physical
     exclusion population at every fitting 10×20 prefix. If the receipt
     is exact its digits are canonical and equal the population size.
     The composition rewrites the population equality at the goal
     before applying the existing canonical correction proof. Earlier
     versions reached the CPU cap or the checker stack limit. The final
     proof passed the pinned ordinary checker under the standalone
     1,200 CPU second cap. Its reproduction target is
     `make verify-roof-physical-correction`. Other adaptive routes and
     full rank/select composition remain open.

345. Match the empty range leaf to its weighted reference.
     Bend checks that any empty narrowed option column gives an exact
     zero native receipt and a zero weighted population. The proof keeps
     the original count of ten columns when applying the compiled geometry
     and covers arbitrary fuel. The extended ordinary check passed after
     the routine CPU limit was reached. Reproduce it with
     `make verify-roof-range-empty`. Nonempty weighted receipts remain
     open.

346. Split the first scan interval across four CPU threads.
     The partitioned prototype returned the same full-board 85-hole ID
     as pass 340. It scanned four disjoint subranges for the first
     column's upper byte and retained the later serial work.
     Wall time was 824.27 s versus 836.91 s for the grouped serial
     prototype. User CPU time was 2,132.58 s versus 802.39 s, and
     maximum RSS was 635.56 MiB versus 199.38 MiB. This single
     paired comparison gave a 1.5% wall-time reduction for 2.66 times
     the CPU time and 3.19 times the RSS. The production counter
     still uses the shared serial scan for this workload.
     See `../artifacts/codec/roof-physical-343/parallel-rank.log`
     and `ParallelRangeRank.bend` in that artifact directory.

347. Check the native range leaf digit normalization.
     Exact narrowed receipts carry normalized digits through the actual
     seed, grouped scheduler, and native lower-band join. The theorem
     covers empty option lists and deferral at any fuel. Rewriting the
     raw receipt before applying the normalization argument avoided
     expanding the concrete radix. The pinned ordinary check passed
     under `make verify-roof-range-digits`. Exact weighted values and
     the range limb bound are separate obligations.

348. Preserve additive splits through mixed-row correction.
     Bend checks that a partition at every forced-mask leaf remains
     additive after requiring any number of mixed rows from zero
     through seven. The proof cancels the now-equal empty and full
     penalties. The routine check passed. The checker rejected a
     scratch mutation that dropped a forced empty row in the induction.
     The particular strict range and complement still need their
     forced-mask split instantiated.

349. Reuse a prepared full-root count to scan the smaller first interval.
     The single-thread CPU prototype used the reproduced 85-hole root
     count from pass 96. For the full-board sample from pass 340,
     it scanned upper bytes 201 through 255 and subtracted their
     exclusion count from the root count. The unchanged later
     columns produced the same complete ID. Wall time fell from
     836.91 to 498.53 s, user CPU from 802.39 to 486.86 s, and
     maximum RSS from 199.38 to 125.36 MiB. This is one paired
     query with the root count already prepared. The earlier
     independent full-root build used 786.51 user CPU seconds.
     The prototype hard-codes the recorded root in its test fixture.
     Five additional checks matched the exact parent count against the
     sum of both intervals at the 85- and 90-hole keys. These included
     four, six and seven fixed columns and both empty interval boundaries.
     With four fixed columns and a prepared parent, the 85-hole scan
     took 1.85 s on the complement versus 3.02 s directly. The 90-hole
     scan took 1.98 s versus 3.95 s. Preparing those parent counts took
     2.48 s and 3.70 s respectively. See `complement-controls.log`.
     Integration needs range correspondence and a verified prepared
     plan. See `../artifacts/codec/roof-physical-343/ComplementRangeRank.bend`
     and `complement-rank.log` in the same directory.

350. Check the native range leaf value and population bound.
     With the exact arithmetic contracts for the grouped scheduler
     and native lower join, every exact nonempty range receipt has
     the weighted count of its narrowed schedule. The proof uses
     the existing scatter addition contract to avoid importing
     the unfiltered charged receipt proof as a dependency.
     A separate bound uses the fact that narrowing never increases
     the product of option-list lengths. Bend checks that the
     narrowed count is at most `2^291`, the existing raw-leaf
     ceiling. The pinned ordinary checks passed at the composed and
     heavy allowances. Configured normalization, arithmetic and
     this count bound still need the canonical receipt composition.

351. Connect numeric intervals to chronological bit order.
     Bend checks that the natural number of a big-endian typed word
     fits its declared width and that comparing those values gives
     exactly the codec's lexical comparison. This applies to eight
     upper bits and all other widths. The routine check passed.
     Reading the physical packed board into that word is a separate
     step of the interval-to-prefix proof.

352. Identify the native shifted byte with the physical upper word.
     Bend checks that reversing the bottom-first word preserves its
     value, including padding into a native 32-bit column. For every
     playable twenty-bit column the actual shift by twelve yields the
     chronological top-eight value. The resulting strict comparison
     agrees with the codec's lexical test against any eight-bit bound.
     The routine check passed. Counting the corresponding union of
     physical prefix subtrees remains open.

353. Match the projected upper block to the full codec column.
     Bend checks that taking the first eight bits from the full
     top-first column gives exactly the reversed typed upper band.
     The argument holds at any cut: appending a lower bit to the
     reversed word leaves its already complete upper prefix unchanged.
     The routine check passed.

354. Supply canonical native receipts for every forced-row range leaf.
     The actual range scan counts the forced-row model on completion.
     The proof covers a missing option column and any supported
     scheduler depth. It composes the numeric value, configured
     arithmetic, digit normalization and the raw-leaf bound into the
     eleven-limb format. The pinned ordinary check passed.
     Reproduce it with `make verify-roof-range-leaf`. The configured
     public correction and the skipped-prefix population still need
     their final composition.

355. Count strict prefix intervals against exact word populations.
     A zero cutoff bit descends into the matching zero population.
     A one cutoff bit charges the entire zero population and
     recurs into the one population. From exact zero-or-one word
     occurrences, Bend checks that this list count is the reference
     rank walk's skipped mass at any chronological route. The routine
     check passed. The roof range counter still needs to supply this
     physical word-population count.

356. Compose the whole configured range correction.
     At every fitting 10×20 prefix and selected column, each exact
     guarded `count_config` receipt has the canonical count of
     the seven-mixed-row narrowed population. The proof checks
     the native prefix and column guards, the configured radix, and
     the exact forced-row leaf supplied to recursive correction.
     It covers arbitrary byte bounds, hole caps and fuel. Deferred
     receipts carry no count. The pinned ordinary check passed.
     Reproduce with `make verify-roof-range-configured`.
     Physical skipped-prefix correspondence and dense rank/select
     composition remain open.

357. Identify the physical upper words kept by range narrowing.
     Bend checks that filtering the byte choices in one scheduled
     column produces exactly the original physical upper layouts
     passing that cutoff, at any histogram address and cursor.
     The compilation of narrowed option lists preserves the same
     result, including order and multiplicity. The routine gate
     passed. The lower-weight and full-board correspondence remain
     separate proof steps.

358. Preserve physical lower weights in the narrowed upper readout.
     Bend checks that the seven-mixed-row model of a narrowed schedule
     equals the sum over selected upper layouts with their original
     lower weights, grouped by holes and parity. Narrowing preserves
     the existing stage, byte and total hole bounds. A scratch
     mutation that selected the first column for later-column
     cutoffs was rejected by the physical upper-word proof.
     The preceding full routine sweep passed 312 entries and both
     standard negative controls. The new range proofs have separate
     focused checks.

359. Count the actual accepted upper and lower layout pairs.
     The weighted range readout equals the number of pairs passing the
     cutoff. The proof distributes the cutoff through pairing and
     uses the exact lower list length for each hole and parity bin.
     The pinned composed check passed in 169.38 wall seconds with
     150.31 user CPU seconds and 3.37 GiB peak RSS. A simpler
     unfolding of the fixed-dimension pair root reached the previous
     check limit. The explicit pair-root rewrite allows the check to finish.

360. Match the native range cutoff to the selected column in codec order.
     The checked comparison uses the first eight bits of the requested
     column of the encoded board at every column index. It preserves the
     harmless missing-column case. A separate checked law identifies those
     same bits at the front of an aligned suffix. The routine check passed.
     Bend rejected a scratch proof that used the next column for all later
     requested indices.

361. Measure a prepared first-byte checkpoint and check exact ranges.
     At 85 holes, a CPU-only one-thread prototype derives the excluded
     count below 196 from the previously prepared full root and the
     complementary interval. Building this additional checkpoint took
     374.43 seconds. With the checkpoint, encoding the same sample whose
     first byte is 201 took 410.59 seconds and returned the same ID as
     the prepared-root comparison's 498.18 seconds. Combined elapsed time
     was 785.36 seconds with 126.14 MiB peak RSS. This is one sample,
     and its extra checkpoint pays back only through reuse. The prototype
     stays outside the public codec.

     Seven CPU-only controls matched independently counted full-board
     layouts with nine fixed columns, including empty and full byte
     intervals and partial last-column prefixes. The whole byte domain
     contained 323,602 exclusions. The receipts are
     `checkpoint-rank.log` and `range-physical-controls.log` in
     `../artifacts/codec/roof-physical-343/`.

362. Count the reconstructed full physical boards under a strict range.
     Bend checks that every pair reconstructs a board with the same
     cutoff result and that the seven-mixed-row model counts exactly
     those boards. It also checks that the physical test reads the
     actual shifted native columns. The pinned standalone physical check
     passed in 359.06 wall seconds, 376.52 user CPU seconds and
     5.67 GiB peak RSS. The production receipt and the composition with
     skipped reference intervals are separate checks.

363. Preserve the selected range when stripping a fixed prefix.
     Bend checks that exact per-word cutoff decisions lift to the whole
     population as long as every full word observes that prefix.
     The native column cutoff agrees with skipping the corresponding
     number of chronological bits. At an aligned route it agrees with
     the comparison against the first eight unread bits. Both new
     routine checks passed. The complete routine rerun stopped at the
     unchanged full-bin entry's CPU limit after 188 passes. The remaining
     entries for that run have separate receipts.

364. Erase redundant prefix tests from the whole counted subtree.
     Two reference rules that agree on words observing the prefix give
     identical counted trees below it. The existing capacity equality
     follows by reading the count of that tree. The routine scope check
     and `make verify-roof-subtree` passed. The composed regression
     used 249.78 user CPU seconds.

365. Correct structural ranks by subtracting earlier exclusions.
     Bend checks that subtracting the accumulated earlier removal
     count from a retained board's structural ID gives its exact
     retained reference ID. It also checks rejection of every excluded
     or structurally invalid board. The routine check passed. Bend
     rejected a scratch mutation that returned the uncorrected ID.
     The focused final run passed all five entries and both standard
     negative controls. The full manifest audit found 319 distinct
     routine passes across the original and continuation batches.
     The unchanged full-bin entry exceeded the 20 CPU second
     routine cap twice and passed at the existing extended limit,
     with 20.77 user and 0.84 system CPU seconds.

366. Check the guarded native range receipt against the physical population.
     The pinned standalone check proves that every completed configured
     range count carries the canonical count of actual excluded full
     boards under the selected-byte cutoff. The theorem combines the
     configured scheduler and all lower-band weights, without runtime
     board enumeration. The check used 1,109.78 user CPU seconds,
     1,127.40 wall seconds and 4.85 GiB peak RSS. The final alignment
     with the reference rank intervals remains a separate gate.

367. Identify physical roof range counts with the intervals skipped by rank.
     Bend checks that filtering the physical board population by a strict
     byte cutoff equals the ordinary reference rank mass at a column
     boundary. Encoding and removing the fixed prefix preserve the
     counts. The pinned composed proof passed in 288.54 wall seconds,
     298.73 user CPU seconds and 4.11 GiB peak RSS. With fewer concurrent
     checks, the unchanged full-bin entry also passed within its original
     routine budget. All 320 routine entries have successful receipts
     across the batches, and both negative controls passed.

368. Try a simpler full-height exclusion that drops the contact test.
     Bend checks that every original fit-and-contact candidate is
     also a fit-only candidate. A gapped-ceiling board with no fit
     is unreachable from empty under the full 20-row history theorem.
     The routine check passed. The checker rejected a scratch
     mutation that removed the gapped-ceiling prerequisite.

     A CPU-only survey of 524,288 seeded raw layouts per key called
     the checked filter on every structurally admitted board. At
     85 holes it excluded 949 of 66,014 admitted layouts (1.438%).
     Only 211 of those layouts had all columns at least 17 high
     (0.320%). At 90 holes the corresponding counts were 2,176 of
     132,839 (1.638%) and 583 (0.439%). The survey found zero
     exclusions that passed the original fit-and-contact filter and
     used 3.22 user CPU seconds and 9.58 MiB peak RSS. The 85-hole
     point estimate is above its 0.508% bit boundary. The 90-hole
     estimate is below its 1.728% boundary. Exact masses remain open.

     In a separate A/B/B/A 85-hole scan over the same raw layouts,
     fit-only took 1,189 ms in both trials, and fit plus contact
     took 1,206–1,215 ms. The filtered outputs differ as expected.
     Shared board generation and structural checks are included.
     This measures membership evaluation. Dense ID performance
     still needs exact counts and a separate benchmark. See
     `fit-only-core-survey.log` and `fit-only-timing.log` in
     `../artifacts/codec/roof-physical-343/`.

369. Compose the native roof range with the ordinary rank intervals.
     The pinned checker verifies that a completed guarded byte-range
     receipt carries the exact excluded mass skipped by reference rank
     at a fitting 10×20 column boundary. The full composition used
     1,348.49 user and 21.24 system CPU seconds, 1,292.33 wall seconds
     and 5.60 GiB peak RSS, within the standalone 1,800 CPU budget.
     `make verify-roof-range-rank` reproduces the same gate. Complete
     native rank and select still need their respective walk proofs.

370. Reduce fit-only geometry to a compact column profile.
     Bend checks that every landed lane occupies at most four rows,
     a column's height and four top cells determine the fit, and the
     whole candidate preserves that substitution. A vertical I fits
     column 15 and fails column 14 although they share height and
     their top three cells. Columns of height at least 16 retain
     the complete fit summary in the fixed top eight rows. The
     existing guarded representatives preserve canonical fit.

     The earlier 85-hole sample contained 400 fit-only exclusions
     among 66,014 admitted boards with the minimum-column-height
     condition imposed on the exclusions. That is 0.606% of all
     admitted boards, above the 0.508% bit-width threshold. At 90
     holes the corresponding count was 1,061 of 132,839 (0.799%).

     A bounded native prototype retained original byte weights and
     counted the height-16 subset on CPU. Its top-four and capped-run
     profiles matched full-board enumeration on a complete word
     and the two 181-bit prefixes of a nine-column fixture, giving
     1, 160,641 and 109,294. The capped-run and guarded representatives
     returned the same relaxed root total in 28.91 and 40.04 user CPU
     seconds with 313 and 429 MiB peak RSS, respectively. Under the
     same 2,097,152-bin cap the top-four profile deferred. These
     receipts omit the seven mixed-row constraints. Final counts and
     the proof of the prototype schedule remain separate.

371. Move each fit check to the shape's rightmost occupied column.
     Bend checks the shifted window for every canonical shape and
     proves that a zero-padded anchor cannot pass. The early prototype
     matched the exact prefix controls with the seven mixed-row
     constraints. At the 85-hole root it returned the same relaxed
     count as the delayed scan, using 7.69 instead of 28.91 user CPU
     seconds and 162 instead of 313 MiB peak RSS.

     Two one-thread CPU prototypes with all seven upper rows
     corrected reported exactly
     `1205984915994693241755103026956384695092973937004541969357`
     exclusions in the height-16 fit-only subset. That is 0.59734%
     of the structural language and reduces the capacity from 198 to
     197 bits. The delayed scan used 572.62 user CPU seconds and
     210 MiB peak RSS. The early scan used 183.95 user CPU seconds and
     59 MiB. The complete-prefix scheduler and the resulting native
     dense codec still need their proof and timing gates. See
     `fit-band-root_exact.log` and `fit-band-early_corrected.log`
     under `../artifacts/codec/roof-physical-343/`.

     With six fixed columns and one CPU thread, interleaved delayed
     and early scans returned the same retained ID and round-tripped
     the same 80-bit suffix. The delayed encode/decode took
     1,982–2,060 / 3,893–3,944 ms and the early version took
     1,625–1,635 / 3,108–3,128 ms. The structural-only control took
     22 / 50–52 ms. In a second interleaved comparison, using direct
     row tracking only for at most 65,536 upper layouts gave the
     same ID in 967 / 2,137–2,205 ms, at about 23 MiB peak RSS
     versus 19 MiB for the early masked correction. The direct
     root run reached its 360 CPU second cap without a count.
     These timings describe one fixed-prefix workload. See the
     `fit-band-bench-*` and `fit-band-adaptive-*` logs.

372. Carry checked representatives through the right-edge fit gate.
     Bend verifies that guarded column classes survive the shift and
     zero padding used by the actual gate. Combined with the existing
     class fit equality, this covers every canonical piece and rotation.
     The pinned check passed in 21.12 wall seconds with 20.31 user
     CPU seconds and about 414 MiB peak RSS. Reproduce with
     `make verify-roof-fit-end-class` under the 60 CPU and 120 wall
     second allowance. The full scan and the
     bridge from the cheaper capped-run symbol remain open. The
     248-byte bridge draft exceeded the shorter proof budgets and
     was set aside under `FitRunDraft/` in the artifact directory.

     An affine lower-table reuse prototype reproduced the exact
     85-hole root count, using 266.08 user CPU seconds and about
     59 MiB peak RSS. The earlier correction took 183.95 user CPU
     seconds on its recorded run. At six fixed columns, interleaved
     controls averaged 4.96 total user CPU seconds per round trip
     compared with 5.00 for reuse, at about 19 MiB in both variants.
     Every run returned the same ID and complete suffix. These
     measurements gave no consistent speedup, so the reuse
     prototype stayed outside the codec. See `fit-band-cached-root.log`
     and `fit-band-lower-*` under
     `../artifacts/codec/roof-physical-343/`.

The A/B/B/A native pilot round-tripped the same 12 spaced boards
per run. Plan build was 2 ms throughout. Structural encode/decode took
202–208/799–820 ms per batch, and the family format took 203/801 ms.
Process peak RSS was 2,048,000 bytes throughout. This pilot showed
no timing difference beyond the spread of the structural runs.

The 36-board follow-up ran both spaced and near-exclusion workloads
in A/B/B/A order. Every batch round-tripped all 36 inputs. Plan build
was 2 ms in seven runs and 11 ms in the first structural run.

| Workload | Structural encode / decode | Family encode / decode | Structural / family peak RSS |
| --- | ---: | ---: | ---: |
| Spaced | 659–660 / 2440–2442 ms | 660–661 / 2434–2444 ms | 2,244,608 / 2,228,224 bytes |
| Near exclusion | 586–589 / 1659–1661 ms | 587 / 1661–1664 ms | 2,277,376 / 2,277,376 bytes |

Mean retired instructions for the whole process, including input
construction, increased by 0.008% and 0.027%, respectively. The two
formats had similar query timings at this sample size. Reproduce with
`make codec-cap-family-bench`. The final measurements are in
`../artifacts/codec-cap-batch36-final.log`.

For the 10×20 two-hole key, the raw capacity is
13,122,489,671,317,846 and the opt-in family capacity is
13,114,606,069,477,774, a 0.060077% reduction. Both require
54 fixed-width bits. A 53-bit ID would require excluding
4,115,290,416,576,854 layouts from the raw capacity, about 31.36%.

All 30 passes from 12 through 41 passed `make test`. The final
suite checked 35 entries and rejected both negative controls.
The final `codec-height-count`, `codec-reachability` and
`codec-cap-gap` native targets also passed. The independent
`make verdict` check requires Lean 4.34.0, which is unavailable
in the current toolchain.

The [codec optimization laws](Proofs/CodecOptimizationLaws.bend) check
fixed-order counted-tree uniqueness, prefix rank and local decode
equivalence, the exact weight of skipped levels, and the least dense ID
capacity with a witness for every smaller capacity. The construction
and lookup performance work follows the staged plan in
[REFERENCE.md](REFERENCE.md#optimizing-the-codec).
The fixture checks rejected dropping the prefix offset or counting only
one assignment of a skipped bit.

The [hole-free compiler](Tetris/CodecHoleFree.bend) builds the even-cell,
zero-hole codec from shared column suffix states. The counted root and
its dense inverse laws check universally for that word language. The
compiled probe builds and checks 10×4 and 10×20 without visiting all
boards, with counts matching the Rust fixtures. The full language
and ID comparison to the original Bend structural rule is checked for
the complete 2×2 and 2×3 fixtures.
Both fixture controls detected the deliberate admission of a hole or a
full floor. In 12 interleaved native invocations per key, median process
wall time was 4.22 ms for 10×4 and 4.31 ms for 10×20. This covers startup,
one build and the ID probes. The 10×20 process reached 2,162,688 bytes
of peak RSS in the three resource-measured invocations.

The [count-driven codec](Tetris/CodecCounting.bend) specializes rank
and select on a suffix count provider. The [generic
laws](Proofs/CodecCountingLaws.bend) check both queries against an
ordered reference tree given exact suffix counts. The [arithmetic
provider](Tetris/CodecArithmetic.bend) computes up to four count values
per column for the even-occupancy, zero-hole model. The [arithmetic
laws](Proofs/CodecArithmeticLaws.bend) check all four boundary counts and
the initial cursor count against the shared tree for arbitrary widths
and row caps. Complete 2×0, 2×2 and 2×3 fixtures check all words, all valid
IDs and the first out-of-range ID. Native 10×4 and 10×20 counts and
endpoint probes pass. The general proof of query-cursor correspondence
and support for positive holes are open. The independent BendTT exporter
reports the generic exact-count premise as out of scope in two query laws.
The ordinary Bend checker accepts both laws.

In 16 interleaved process invocations per implementation and shape,
median startup, build and endpoint query time was 3.38 ms for arithmetic
and 3.49 ms for the shared tree at 10×4. At 10×20 it was 3.41 ms and
4.09 ms, respectively. At 10×20 the arithmetic process reached
1,605,632 bytes of peak RSS against 2,195,456 bytes for the shared tree
in each of three runs. An eight-process interleaved query comparison
per implementation and shape ran 30,000 round trips on one root per process.
The arithmetic profile reached about 425,000 versus 467,000 round trips/s
at 10×4 and 102,000 versus 110,000 at 10×20. The smaller profile trades
away some repeated-query throughput on these workloads. The ordinary
checker rejected separate mutations to the height sum and the empty-column
transition.

The closed-form height sum now finds the total weight of all possible
positive heights with division and multiplication. The modulo-based
parity toggle also agrees with the recursive reference at every
height. In a 12-process interleaved comparison with 30,000 checked
round trips per process, the updated provider reached 444,000 round
trips/s at 10×4 and 117,000 at 10×20. The prior count-only implementation
reached 424,000 and 102,000, and the shared tree reached 466,000 and
109,000. The profile stores the same count values per column. At 10×20
the updated native probe reached 1,622,016 bytes of peak process RSS in
all three samples. The fixtures preserve the dense IDs, and the universal
laws rejected separate wrong-divisor and wrong-modulus mutations.
A candidate with special cases for caps below four was slower at both
shapes and was discarded.

The [modular codec](Tetris/CodecModular.bend) supports zero holes for
all three occupancy moduli. It stores two sets of residue counts per
column boundary and uses grouped arithmetic to pick one height per
column. The [grouped-count law](Proofs/CodecModularLaws.bend) checks the
sum for all caps and weight values. Complete Bend fixtures match every
word and ID with the structural builder at 3×2, 2×3 and 4×2.
The native suite also compares all 65,536 words at 4×4 and compares
the boards returned for 30,000 IDs per shape at 10×4 and 10×20 with
the earlier arithmetic codec. The count law or the fixtures caught
separate mutations to the group remainder and residue order.

In a 12-process interleaved benchmark with 30,000 checked round trips
per process, the guarded modular API reached 690,000 round trips/s
at 10×4 and 366,000 at 10×20. The previous arithmetic codec reached
439,000 and 117,000, while the shared tree reached 458,000 and 108,000.
At width ten the modular profile stores four counts per boundary,
including the terminal boundary.

The guarded native builder accepts 10×26 and rejects 10×27 under its
conservative 48-bit bound. The native probes also confirm rejection
of invalid geometry, positive hole budgets, and out-of-range IDs.
Universal modular query equivalence and checked native bounds remain
open. Independent kernel verification of
the new law requires the unavailable Lean 4.34.0 toolchain.

The [wide zero-hole codec](Tetris/CodecWide.bend) uses two
native limbs per count. The [unified constructor](Tetris/CodecZero.bend)
keeps the native path for keys admitted by its guard and selects wide
counts for the rest of the zero-hole catalog geometry. The
[wide laws](Proofs/CodecWideLaws.bend) check normalization, addition,
scaling, both subtraction cases, and numerical ID conversion.
They also check constructor availability and the `32^14` upper
bound on the number of height vectors. The checker caught separate
mutations that dropped an add carry and a subtraction borrow.

An independent arbitrary-precision residue recurrence matched the native
wide count on all 378 width and row-cap pairs. The first and final IDs
round-tripped for every pair. The 14×28 case has
57,749,556,422,928,464,669 IDs. Native tests select and rank ID `2^48`
and the final ID at 12×28, 13×28 and 14×28. An independent oracle matched
24 decoded boards at those shapes. A 12-process interleaved comparison
with 30,000 checked round trips each measured approximately 210,000
round trips/s at 10×4 and 160,000 at 10×20 after switching wide select
to skip complete groups. The initial wide variant reached 173,000
and 127,000. The original native path reached 702,000 and 370,000.
Universal query correspondence, wider positive-hole counts, and
native arithmetic bounds beyond these checks remain open. The
independent kernel requires unavailable Lean 4.34.0.

The [factored codec](Tetris/CodecFactored.bend) implements the algebraic
constructor with a constant-sized persistent plan. It counts suffixes
by binomial column factors and inclusion–exclusion on rows. The
[row laws](Proofs/CodecFactoredLaws.bend) check both pointwise cancellation
and exact total weight over any finite collection of completions. The
checker rejected a scratch mutation that added the full-row terms.
Complete fixtures of sizes 1×2, 2×2, 3×3 and 4×2 match the original
structural predicate, rank and select. At 10×4 the native probe matches
58,623,895 IDs for one hole and 396,487,310 for two holes, checks both
ends and the first out-of-range ID, and matches 128 sampled decoded
boards per key against the graph. The sample also checks rank after
decoding. Every stored suffix count in the certified count-only
builder agrees for both 10×4 configurations. Three isolated native
runs of the two-hole codec took a median of 1.69 seconds for 512 checked
round trips at 1.66 MiB peak process RSS. Universal equivalence of the
executable count, support for larger geometry, and independent kernel
verification remain open.

The optional algebraic power table stores 7,260 coefficients for
10×4 with two holes. Four interleaved native runs per backend measured
a median of 0.11 seconds for 512 checked round trips, including process
startup and construction, at 1.83 MiB peak process RSS. That revision's
table-free path took 2.12 seconds and 1.64 MiB, versus 1.70 seconds
and 1.66 MiB for the previous table-free revision. Bypassing cache
lookup in the inner function did not recover that slowdown.

Three additional [laws](Proofs/CodecFactoredLaws.bend)
cover lookup by exponent, the exact payload size and the budget bound.
The native probes audit all stored suffix counts for one- and two-hole
10×4 keys with and without the table. A budget of 7,259 coefficients
takes the table-free path for the two-hole key. A wrong exponent
was rejected by the native probe. A false payload size was rejected
by the ordinary checker.

The subsequent traversal follows the cached trie during the row sieve
itself. Three more laws check height lookup, the coefficient vector
after any complete path, and the cache-miss outcome when the
coefficient budget does not fit. The checker rejected swapped row
branches and an off-by-one height lookup. Four interleaved runs per
revision at 10×4 with two holes reduced median wall time for 512
cached round trips from 0.10 to 0.08 seconds. Peak process RSS rose
from 1.83 to 1.84 MiB. The table-free medians were 2.12 and 2.11
seconds. The universal correspondence between the cached dot product
and the residual board count remains open.

Four [convolution laws](Proofs/CodecConvolutionLaws.bend) connect
the cached coefficient representation to one exact column
multiplication. They show that summing through the hole cap before or
after that multiplication gives the same coefficient, including in
the executable flat layout. The checker rejected skipping the zero-hole
bucket and shifting the prefix table by one slot. Four interleaved
runs per revision at 10×4 with two holes showed the same cached median
of 0.08 seconds and table-free medians near 2.10 seconds for 512 round
trips. Peak process RSS was unchanged in both modes.

The cache now builds powers directly from a cumulative seed. Two
more [laws](Proofs/CodecConvolutionLaws.bend) prove identical
coefficients across the entire table after one or any number of
multiplications. The [prepared lookup law](Proofs/CodecFactoredLaws.bend)
uses that result to retain the same exact coefficient contract. The
native 6×6 three-hole probe checks a 52,464-coefficient table,
24 round trips, and 18,955,444 IDs, matching the certified count-only
builder's capacity. Six interleaved process runs per revision measured
39% fewer median retired instructions for construction and capacity
reporting. Peak process RSS fell from 2.98 to 2.73 MiB. Both wall-time
medians rounded to 0.01 seconds. The checker rejected a mutation
that advanced the seed before storing exponent zero.

The [factor-order laws](Proofs/CodecFactorOrderLaws.bend) show that
the partial-column factor can move across any number of full-column
factors at a shared table cap. Bend checks the residue wrapping,
hole guards, weighted double sum, full table equality, and canonical
residues of the generated factors. It also checks that the two
executable table-free branches agree for a canonical query and
normalized factors. The table-free path now uses a cumulative
product for such queries. At 10×4 with two holes, four interleaved
runs per revision of 512 checked table-free round trips reduced
median wall time from 2.11 to 2.00 seconds and median retired
instructions by 3.7%, with unchanged 1.66 MiB peak process RSS.
The proof checker rejected an altered residue adjustment and a cumulative branch that omitted the repeated
factor.

The [cap laws](Proofs/CodecCapLaws.bend) prove that a smaller column
factor is exactly a filter of the larger factor, restriction preserves
every retained coefficient through repeated convolution, and a
budgeted cache query gives the on-demand result at a smaller cap.
The `restrict_holes` constructor shares a table between codecs at the
same geometry. The native audit reuses the 7,260-coefficient 10×4
two-hole cache for zero and one hole, matches every stored reference
suffix count, and checks sample IDs and the cap-increase rejection.
Six interleaved runs per mode constructed 6×6 codecs for caps one,
two, and three and reported the same three capacities. Sharing reduced
logical coefficient positions from 118,044 to 52,464, median retired
instructions by 41%, and peak process RSS from 4.36 to 2.75 MiB.
Both wall-time medians rounded to 0.01 seconds. The checker rejected a
discarded cache-hit result, and the native probe rejected a version
that permitted raising the cap.

The [cache domain laws](Proofs/CodecCacheDomainLaws.bend) complete
the comparison between cached and table-free factored queries.
The executable guard rejects cached lookups outside the prepared
height, exponent, hole cap, or positive matching modulus. Bend checks
the signed row tally and suffix count, then capacity, encode and
decode for plans built with any prepared table. The native coverage
probe checks fallback from tables with the wrong modulus or too
little height, exponent, or hole cap. Removing the hole-cap check
was rejected by both the checker and the native probe.
The `compile_reusing` constructor also reuses tables across
geometries. Its native audit shares the 10×4 two-hole table with a
6×3 one-hole plan and matches 9,879 IDs, every stored reference
suffix count, and sampled rank and select results. For 512 checked
10×4 two-hole round trips, four interleaved runs per revision left the
cached wall-time median at 0.08 seconds and peak process RSS unchanged.
The guard raised median retired instructions in cached mode by 0.3%.
Exactness against the structural board language remains open.

The [binomial laws](Proofs/CodecBinomialLaws.bend) count distinct
free-cell words with exactly the requested holes. They connect the
Pascal coefficient to the generated ordered list of column terms and
check that the executable multiplicative step has zero remainder.
The writer evaluates the recurrence with one running coefficient.
The remaining bridge must prove that the column masks supply the
correct free-cell counts and that the combined factors count precisely
the completed boards in the residual language.

The [row sweep](Tetris/CodecRowSweep.bend) now provides an unsigned
suffix count with two rolling layers and a fixed-size prepared plan.
Its [local laws](Proofs/CodecRowSweepLaws.bend) check the binomial
step, product multiplicity and the empty and full row decisions.
The native probe checks rank on every board and select on every ID
in four tiny fixtures. It also checks 128 sampled IDs plus the
boundaries and every stored reference suffix count on each of 10×4
with two holes, 6×6 with three holes and 9×5 with two holes. The
last has 1,145,436,868 IDs and extends beyond the signed factored
backend's native guard. The 10×4 audit rejected a scratch version
that ignored holes in the first unfinished column. Universal
suffix-count correspondence remains open.

Six interleaved runs per mode measured 512 checked 10×4 two-hole
round trips, including startup and construction. The row sweep took
a median 0.21 s at 1.77 MiB peak RSS. On the same workload, table-free
inclusion–exclusion took 2.00 s at 1.69 MiB and the 7,260-coefficient
cache took 0.08 s at 1.81 MiB. Skipping empty states and rejected
writes before indexing reduced the row sweep's retired instructions
by 7.3% from its first implementation.

The [wide row sweep](Tetris/CodecRowSweepWide.bend) accepts the full
catalog and stores counts beyond the 48-bit native word size. Three [digit laws](Proofs/CodecDigitsLaws.bend)
check value-preserving addition, scaling, and scalar lifting.
Removing an incoming carry was rejected by the ordinary checker.
The native checks matched all 378 zero-hole capacities against
the dedicated height codec. They checked 128 10×4 two-hole IDs
against the memoized structural codec and checked wide round
trips at 10×20 with two holes. The 14×28 saturated-cap count
matched a separate parity calculation with 8,190 even and 8,192
odd allowed row masks. It has a 391-bit capacity and round-trips
ID `2^335` and the last ID. The 14×28 zero-hole probe also
matched the reference capacity and checked IDs at and beyond
the scalar boundary. Universal board-language correspondence
and the machine-checked native bounds remain open.

Six interleaved 10×4 two-hole runs per mode with 512 checked
round trips measured a 0.225 s median for the hybrid wide
constructor and 1.305 s when using limbs for every suffix. The
scalar median was 0.23 s after sharing the transfer and 0.22 s
before. Peak RSS for the hybrid was 1.80 MiB. An isolated 14×28
saturated-cap probe completed construction and three checked
round trips in 5.00 s at 1.81 MiB peak RSS.

The [unrestricted row transfer](Tetris/CodecFreeRows.bend) keeps
a single all-empty flag and up to four counts by residue. It
uses neither the hole axis nor the started-column axis when the
hole budget cannot bind. Six [laws](Proofs/CodecFreeRowsLaws.bend)
check the Pascal weights, empty and nonempty partition, split
scaling formula, modulus-four convolution and empty finish.
The scalar fixtures compare every board and ID at and immediately
below the shortcut cutoff over all three catalog moduli.
The checker rejected a swapped residue transfer. A direct 2×2
prefix check rejected taking the shortcut one hole too early.
An independent 12×28 saturated count matched the 334-bit capacity
from row weights `[990, 1024, 1056, 1024]` and checked ID
`2^300` and the last ID. The 14×28 parity fixture retains its
independently checked 391-bit capacity.

For six interleaved runs, the 14×28 saturated probe took 0.03 s
median wall time at 1.75 MiB peak RSS for construction and three
checked round trips. The preceding grouped sweep took 4.87 s at
1.83 MiB. Median retired instructions fell by a factor of 160.
On 512 checked 10×4 two-hole round trips the medians were 0.21 s
and 0.22 s, respectively.

The [hole-bound laws](Proofs/CodecHoleBoundLaws.bend) prove the
catalog's per-column and whole-board hole bounds from its actual
32-bit masks. A saturated cap gives exactly the same counted
reference tree as erasing the cap, including the same dense
rank and select order. The executable cutoff checks in both
directions, and its restored budget admits every measured
unfinished rectangle after subtracting the packed prefix
charge. The checker rejected a cutoff one hole early or late
and a restored budget with an extra hole. The restoration law
is an arithmetic result about the measured completion.
The reachable state and executable count still need an
end-to-end correspondence, including the native arithmetic bounds.

The [streaming charge laws](Proofs/CodecPrefixChargeLaws.bend)
check the actual packed-cell append, exact hole charge over any
fitting top-first prefix, and restoration of that charge in the
factor builder. They also check the executable 32-bit debit and
rejection against natural-number payment. The local restored
balance persists while a column remains open. Closing it retains
the paid balance, updates the row intersection and union, and
clears the exact current word. The induction from a full board
prefix to its reachable row masks, geometry and residue remains
open, as does the complete row-count proof. The checker rejected
a dropped debit, a reset to a nonzero word, and a lost occupied bit.

This change uses the proved physical population count in the
factor builder. In six interleaved native runs per revision,
the 512 checked 10×4 two-hole round trips took a median of
0.22 s versus 0.21 s, with retired instructions up 2.3%.
The 14×28 unrestricted fixture measured 0.025 s versus 0.02 s
for construction and three checked round trips.

The row sweep now also skips the rolling tables when the remaining
budget covers the holes that the unread cells can still spend.
The first-column limit is attained by an all-empty tail below an
occupied cell, or by a top cell followed by empty cells in an
unstarted column. Five checked [laws](Proofs/CodecPrefixChargeLaws.bend)
establish those witnesses, the general first-column bound, the
cutoff at equality and the combined budget guarantee with untouched
columns. The checker rejected lowering the started-column bound
by one and delaying the cutoff at equality. A native 10×20 probe
after 19 leading zeros in the first column agrees with an
independent parity count at the unread-cell bound of 171 holes.
Six interleaved runs per revision took a median of 14 million
retired instructions for that single prefix count, down from
781 million. Median peak memory footprint fell from 1.52 to
1.13 MiB. The 512 checked 10×4 two-hole round trips still took
0.22 s, with 0.19% more retired instructions. The standard
10×20 two-hole and saturated 14×28 fixtures retained their
median times of 0.27 s and 0.03 s. Both native row-sweep suites
and the ordinary proof suite passed. Independent kernel
verification needs the pinned Lean toolchain.

#### Board codec iterations

1. Share the remaining-length geometry between the residual transition
   and both suffix counters. The [geometry laws](Proofs/CodecPrefixChargeLaws.bend)
   recover the untouched columns and unread cells from a valid decomposition
   and check that the transition closes exactly on the last cell.
   Both proofs reuse the existing quotient-and-remainder law.
   The checker rejected an off-by-one change in each calculation.
   All 29 ordinary entries and the scalar, wide, and factored native
   suites passed. Median retired instructions differed by less than
   0.1% across the 10×4 query, 10×20 and 14×28 probes.
2. Prove the split works for every remaining length at a positive
   column height. Rejoining its result recovers the input exactly,
   and the returned offset always fits inside a column.
   The proofs reuse the same arithmetic as the wide ID digits.
   All 29 ordinary check entries passed. Isolated negative controls
   rejected dropping the whole-column count and returning an offset
   that preserves the length while overflowing the current column.
3. Generalize the factor-order proof for taking one step backward.
   The [cursor law](Proofs/CodecPrefixChargeLaws.bend) checks both
   coordinates after consuming a cell, including the step from an
   exact column boundary into the next column. The residue-only
   result follows by projecting the same proof. The checker rejected
   failing to decrement within a column and failing to borrow at
   the column boundary. All 29 ordinary check entries passed.
4. Compare a native cursor carrying both coordinates with the
   existing division-based cursor. Six interleaved runs per variant
   preserved the checked counts and round trips across the 10×4
   queries, standard 10×20, and the zero-hole and saturated 14×28
   probes. Median retired instructions differed by at most 0.05%
   and median peak memory footprint was identical. Keep the
   smaller runtime cursor and share the decrement operation with
   the proof library's existing remainder retreat. All 29 ordinary
   checks passed, including both isolated decrement mutations being rejected.
5. Prove [wide multiplication by splitting a digit](Proofs/CodecDigitsLaws.bend).
   The two-part operation returns the same value, digit and carry
   as direct division at the combined radix. For a bounded digit
   and a carry smaller than a positive factor, the product plus
   carry fits below radix times factor and the outgoing carry
   stays smaller than the factor. All 29 ordinary checks passed.
   The checker rejected losing the incoming carry to the upper
   product or dropping the place value of the upper remainder.
6. Use one pass through the wide count for a large row weight.
   The [digit law](Proofs/CodecDigitsLaws.bend) equates the whole
   result with direct scaling, including its digit representation.
   Removing factor splitting makes the scalar convolution proof
   reduce directly. The native suite checks 32,770 products
   against the former scaling formula, covering every factor
   through 16,384 on maximal and alternating three-digit counts.
   An incorrect starting carry fails the checker. In six interleaved
   runs per revision, the saturated 14×28 probe retired 19.7% fewer
   instructions and saturated 12×28 retired 2.9% fewer. The 10×4
   repeated-query, standard 10×20 and zero-hole 14×28 probes stayed
   within 0.1% of baseline instructions. Median peak memory
   footprint was identical in all five comparisons. Both native
   row-sweep suites and all 29 ordinary entries passed.
7. Apply the carry bound to both stages of a split product.
   For a normalized input digit and a carry below the factor,
   the [bounds law](Proofs/CodecDigitsLaws.bend) checks the two
   partial products against their own radices and keeps the
   final carry below the factor. Small boundary witnesses show
   why both input conditions matter. All 29 ordinary checks passed.
8. Prove the entire Pascal row weighs exactly `2^n` for `n`
   free cells. The [binomial law](Proofs/CodecBinomialLaws.bend)
   follows from a recurrence for any tail of a Pascal row. The
   result gives the residue counters a single budget for every
   combination of occupied and empty cells. All 29 ordinary
   checks passed, and the checker rejected dropping a weight
   from the sum.
9. Bound the weights produced by the unrestricted residue loop.
   The [row laws](Proofs/CodecFreeRowsLaws.bend) give one budget
   for all four bins and bound each bin by 16,384 for widths
   through 14. The budget holds for arbitrary row flags and
   moduli. The checker rejected doubling a deposit. All 29
   ordinary checks passed.
10. Tie the row-weight budget to the catalog query width.
    The [suffix law](Proofs/CodecPrefixChargeLaws.bend) proves
    at most thirteen untouched columns for every valid key
    and in-range nonempty query. A boundary witness reaches
    thirteen on a 14-column board and produces fourteen one
    cell beyond the range. All 29 ordinary checks passed.
    An isolated profile precomputation matched the benchmark
    counts. It reduced retired instructions by 3.5% on saturated
    14×28 and raised them by about 1% on saturated 12×28 and
    the standard and zero-hole probes. Keep the existing loop.
11. Bound each individual grouped factor by 1,716 for at most
    thirteen untouched columns. The [binomial laws](Proofs/CodecBinomialLaws.bend)
    prove this exact maximum, with six picked and seven spare cells
    reaching it. A fourteen-cell witness reaches 3,432 and makes
    the width premise material. Share the arithmetic helper for
    transporting an upper limit across equality. All 29 ordinary
    checks passed.
12. Prove the state decoded from every natural index inside
    the rolling table's logical size has bounded active columns,
    holes, and residue. The [row-sweep law](Proofs/CodecRowSweepLaws.bend)
    reuses quotient and remainder bounds at each radix. Literal
    witnesses exercise the last slot and the first index outside
    the table. Increasing the decoded column count fails the
    checker. All 29 ordinary checks passed.
13. Use the [natural slot](Tetris/CodecRowSweep.bend) as the
    input to the native address conversion. The
    [slot laws](Proofs/CodecRowSweepLaws.bend) prove that packing
    bounded coordinates stays inside the logical table and that
    decoding the packed slot recovers the original state. The
    checker rejected exchanging the hole and residue fields.
    All 29 ordinary checks and both native row-sweep suites
    passed. Six interleaved runs per variant showed less than
    0.1% change in median instructions and equal median peak
    memory footprint across the four probes.
14. Prove the reverse slot round trip at every positive modulus.
    Repacking a decoded natural index recovers that index.
    Together with the forward bounds and inverse, this gives a
    bijection between bounded row states and logical table slots.
    All 29 ordinary checks passed.
15. Prove that a representable natural slot survives conversion
    through the executable U32 address. The proof uses generic
    word-increment and conversion lemmas, then instantiates the
    result at 32 bits. A boundary check covered a packed slot,
    and a three-bit wrap witness checked the need for the range
    premise. All 29 ordinary checks passed.
16. Bound the tracked table at catalog dimensions by a
    sixteen-bit range and discharge the U32 conversion
    premise for bounded row states. The cutoff itself bounds
    the cap whenever the table is used. The proof composes
    symbolic word widths to avoid expanding large numerals.
    All 29 ordinary checks passed.

17. Prove that both grouped coefficient walks produce exact
    Pascal weights after any allowed number of steps, and each
    weight is at most 1,716 at catalog width. The
    [walk laws](Proofs/CodecRowSweepLaws.bend) model the shared
    recurrence. Two isolated benchmarks rejected first-row
    seeding and bit-mask residue updates. On the 10×4 repeated
    queries they increased instructions by 4.6% and 1.5%,
    respectively. All 29 ordinary checks passed.

18. Prove the final tally's arithmetic progression enumerates
    exactly the logical slots in the requested residue. The
    [lane laws](Proofs/CodecRowSweepLaws.bend) prove the stride,
    in-range indexing, and decompose any member back to its
    ordinal. A prototype that filtered last-row writes increased
    instructions for repeated 10×4 queries by 18.4%, so the
    production tally keeps its existing transfer. All 29 ordinary
    checks passed.
19. Prove that comparing two packed numbers first compares
    their high parts and uses their low parts only to break
    a tie. The [order law](Proofs/CodecDigitsLaws.bend) holds
    at any positive radix for bounded low digits. All 29
    ordinary checks passed. Swapping the low-digit comparison
    fails the checker.
20. Prove that the executable wide comparison agrees with
    natural numeric order for every pair accepted by the
    validity check at a positive radix. The
    [comparison law](Proofs/CodecDigitsLaws.bend) reuses packed
    order and descends through the digit chains. The production
    validity check uses the native radix and eleven-digit limit.
    All 29 ordinary checks and both native row-sweep suites passed.
    Boundary witnesses crossed a digit boundary and rejected a redundant
    zero. The checker rejected reversing the order of zero and a
    positive number. The optional kernel check requires Lean 4.34.0.

Compared with the pre-iteration baseline at `6471165f`, the final native
wide binary retired 19.7% fewer instructions on the saturated 14×28 probe
and 2.9% fewer on the saturated 12×28 probe. The 10×4 repeated-query,
standard 10×20 and zero-hole 14×28 probes stayed within 0.1%. Each median
uses six runs per revision with interleaved order. Median peak footprint
differed by 16 KiB across the probes.

The [memoized structural compiler](Tetris/CodecMemo.bend) extends the
nonenumerating construction to positive hole budgets and all three
cell moduli. Six [laws](Proofs/CodecResidualLaws.bend) check its dense
bijection against the streaming rule. Complete small fixtures match
the original structural language and rank order. The 10×4 native
probes pass for one and two holes. A packed index and reuse of the dead
suffix reduced individual process peak RSS samples from 4,554,752 to
3,932,160 bytes and from 7,110,656 to 5,980,160 bytes, respectively.
The interleaved median wall times were 50.39 ms and 112.53 ms with the
final builder, including process startup, the build, and the ID probes.
The wall-time comparison did not establish a speedup. The fixtures
detected deliberate omissions of the hole charge and cell residue.
The two final 10×4 runs used 5,901 and 11,564 entries in the build cache.
These are memo entries, before any merging of distinct states that
have equal decision subgraphs.

The [count-only compiler](Tetris/CodecMass.bend) retains exact suffix
counts for the streaming structural language, including positive hole
budgets. Six [laws](Proofs/CodecMassLaws.bend) check exact count, rank and
select for every well-typed cache and at the public capacity, encode
and decode entry points. The checker also accepted a fixture with an
entry stored under a different state's key and rejected scratch
changes to the branch sum and whole-state comparison. Full small-word
comparisons against the structural builder cover moduli one, two and
four. Native 10×4 tests compare 2,000 decoded IDs for each of one and
two holes against the graph. Independent kernel verification requires
Lean 4.34.0, which is unavailable on this host.

Both builders now erase the cost of proving cache-hit equality. In
12 interleaved process runs per configuration, the graph's 10×4
two-hole startup, build and endpoint probes fell from 114.78 ms to
22.12 ms. The count-only builder took 19.71 ms and used 3.69 MiB peak
process RSS against 5.72 MiB for the graph. For one hole the updated
graph and count-only variants took 12.59 ms and 11.42 ms, with peaks
of 3.77 MiB and 2.67 MiB. Adding 2,000 checked round trips at two holes
took 33.57 ms end to end with the updated graph and 91.33 ms with
counts. The graph remains faster for repeated queries.

The [packed query image](Tetris/CodecPacked.bend) projects the count
memo into a native array with two machine words per internal slot.
Terminal and rejecting suffixes share reserved addresses. The builder
checks each residual link and its count, and writes only backward
links. The [packed laws](Proofs/CodecPackedLaws.bend) prove link
encoding, the packed value bound, and exact rank and select edge
steps. A separate audit confirmed their scope. The native probe
matches 2,000 decoded IDs per 10×4 key for one and two holes and
checks rejection and maximal link values. The 10×4 keys use 5,333
and 10,625 populated records. Native array payloads are 128 KiB
and 256 KiB, including capacity rounded to a power of two.

In the 10×4 two-hole interleaved comparison, packing used 3.92 MiB
peak process RSS versus 5.72 MiB for the graph. Startup, build and
endpoint probes took 34.25 ms for the packed image, 21.39 ms for
the graph and 18.87 ms for the count map. With 2,000 checked round
trips included, those times were 47.47 ms, 32.47 ms and 88.09 ms.
A 30,000-round-trip comparison including construction measured
233.28 ms for the packed image and 181.76 ms for the graph, with
4.39 MiB and 6.21 MiB peak RSS. The proof checker rejected a swapped
link encoding and an incorrect one-edge route. The independent
kernel check requires Lean 4.34.0, which is unavailable here.

The proof of whole-image agreement, broader native count bounds and
a validated persisted image remain open.

The [image checker](Tetris/CodecImageCheck.bend) replays both branches
of a packed array against the streaming residual rules. A present
result carries an exact count, and its [law](Proofs/CodecImageCheckLaws.bend)
connects that count to the reference tree. The [versioned row
snapshot](Tetris/CodecPackedSnapshot.bend) supports independent
loading through replay, with limits on records and visits. Checked
fixtures reject a forged dead root, a wrong branch count, an address
that would wrap during array access, mismatched key or version,
row-count mismatches and exhausted budgets. Three separate mutants
triggered the branch-count, address and full-key fixtures.

The 10×4 native runs replay 5,864 states for one hole and 11,528 for
two holes. Direct replay and snapshot load each compare 2,000 decoded
IDs per key against the graph. Across 12 interleaved runs per mode,
the two-hole median was 20.5 ms to verify an existing array and
21 ms to hydrate and verify a row snapshot. The interval excludes
the original build and query probes. A 10×5 two-hole snapshot also
loaded, checking 38,975 states for 4,310,476,895 IDs. A load-only native
probe decoded a precomputed literal. Its generated C includes no
codec builder or scalar reference function. The universal theorem
for complete loaded-image query equivalence and a byte-level file
format remain open. The independent kernel requires Lean 4.34.0,
which is unavailable here.

The new [ReturnSearch.bend](Tetris/ReturnSearch.bend) searches from the empty
board and each discovered exhausted-bag board of height at most one. It requires
every completed board to remain at height at most six and every branch to reach
a low bag boundary within five bags. The producer branches on all available
pieces, searches one move after seeing each piece, and deduplicates exact
successors. Its separate Bend acceptance pass replays every branch, enforces
the 35-placement bound, checks entry from `Game.init()`, requires every leaf
board to have a solved root, and rejects conflicting choices for the same
visible turn. There is **no checked return candidate yet**. Bend checks that
any verified family composes into safe play for every finite legal prefix
from the actual initial state. A companion law proves that one lookup on the
visible turn reproduces every recorded placement.

The verifier now requires every root board to lie in the height-one return
target, and a checked Bend law extracts this property for the whole family.
Further checked laws prove exact board-membership lookup, exact successor and
clear-count equality before treating two placements as duplicates, and equality
of the direct move scan with the reference action-list scan. The placement
coverage and uniqueness laws establish exactly one representative per
successful outcome within the envelope.

A native pilot at structural fuel 32 returned UNKNOWN on one and four threads.
Four threads reduced wall time from 7.32 to 2.30 seconds, with peak RSS 1.67
versus 2.21 MB. The eight-hour runner now tries successive fuel values so a
time-limited run retains completed-budget evidence. It reports elapsed time
and sampled RSS every minute during long attempts. Live Bend progress also
records root counts and heights, first-piece branch status, and placements
tried and queued at the first move of each root. The subtree solver runs as
before, with checked equivalence for the batch checkpoints. The present search
recomputes overlapping subgames and can retain large response trees. The
depth cap gives no practical fixed memory guarantee.

Sorting moves by a fixed height/clear/move score slowed a paired fuel-32 run
from 2.24–2.25 to 4.17–4.69 seconds, so the active search retains its canonical
placement order and full backtracking. The score would not by itself establish
one global policy when backtracking can select a different move for the same
visible turn.

At structural fuel 36 on four threads, direct scanning reduced paired wall
times from 8.47/8.48 to 7.11/7.13 seconds and user CPU time from 28.34/28.36
to 23.65/23.66 seconds. The result stayed UNKNOWN, and a separate RSS sample
reported 2,277,376 bytes for both versions. This does not establish performance
at the full eight-bag horizon.

The eight-hour run used revision `28f8ab60`, four low priority native threads
and a 1 GiB sampled RSS cutoff. Fuel 32, 36, 40, 44, 48 and 52 finished with
UNKNOWN in 3 s, 8 s, 43 s, 4m 11s, 22m 44s and 1h 51m 35s, respectively.
They tried 99, 111, 117, 123, 129 and 135 distinct first placements at the empty
root. No root was solved. Fuel 56 received the wall cutoff after 5h 40m 37s
without finishing the first batch. Peak sampled RSS was 2,272 KiB. Structural
fuel counts solver calls and backtracking. Reaching a return after two bags
requires fuel 57 even if every placement is the first choice. This run did
not reach its eight-bag placement cap. Closure remained unresolved.

The search now offers a placement beam with default width four. It limits the
player's choices at each revealed turn and keeps all legal draw obligations.
A separate short circuit skips later draw checks once one has failed. At fuel
64 on four threads, the new width-four search took 2.12 seconds in both paired
runs, versus 6.29 and 6.15 seconds with the same short circuit at width zero.
Width two reached fuel 100 in 1.03 seconds. All ended UNKNOWN. The beam
search has yet to produce a closed return family.

The next pass dispatched all seven opening-piece lanes together and skipped
exactly redundant height and move generation work. At width four and fuel 72
on eight threads, the previous build took 8.89–8.92 seconds and the updated
build took 2.69–2.84 seconds. At fuel 80, one comparison took 28.91 versus
11.24 seconds. Both workloads returned UNKNOWN. The new defaults use up to
eight available native threads. The parallel checkpoint and pruning
equivalence laws passed the ordinary Bend checks.

Lane profiling identified T as the most expensive opening at fuel 72,
width four. Splitting its batch at eight threads or more and eliminating
duplicate scans for rejected successors reduced the next fuel-80 pilot
from 11.77 to 8.30 seconds. Bend checks that this schedule returns the same
ordered lane result and the same count as serial execution. The exact
per-lane cache prototype had low reuse and was slower at every tested
capacity, so it stayed outside the runner.

Opt-in renewal diagnostics now report complete recursive work, placement
filtering, depth-specific failure reasons, sampled wider-beam outcomes and
outstanding root and draw obligations. Lane snapshots include local remaining
fuel and distinguish direct return hits from completed placement continuations.
Isolated lane profiles capture wall and CPU time. The fast search executable
retains its original code. At fuel 72,
width four and eight threads, the diagnostic executable returned the same
UNKNOWN in 10.46 seconds, between fast controls at 2.74 and 2.00 seconds.
The generator equivalence proof and the finite diagnostic comparisons passed.

The fair opening scheduler now runs the ranked placements as resumable jobs
within each first-draw lane. The ordinary Bend checks passed the fuel
partition, initial worker state and ordered publication laws. A matched
60-second pilot reached all 28 opening jobs at width four. Neither schedule
solved any of the seven opening draws. The longer eight-bag fair run spent
about 99.7% of its expansions in the last bag and left all opening draws
unresolved. The follow-up uses the fair schedule at width four with a five-bag
cap. A return at the fifth exhausted-bag boundary is eligible. If it fails,
the branch stops at 35 placements. Each accepted root is checked against that
same cap.
See [the trial results](REFERENCE.md#search-trials).

In the five-bag width-four trials, late occupied-row ranking raised the
rate of direct target hits. Combining it with exact terminal probing and
skipping unavailable draws raised the measured rate from about 1.77 to
6.79 hits per second. The empty root still had zero solved opening draws.

The follow-up retained a direct fixed-column cell count, a six-placement
scoring window, and a tighter final-piece cell budget. Repeat trials reached
9.95–9.99 hits per second and left all seven opening draws unresolved.

The ordinary Bend suite checks twenty-nine entries and two negative controls. The
public index links 409 laws to their proof bodies across 42 subjects. The
original monolithic proof entry exceeded its 10-second CPU cap during the value
work. Splitting strategy and bounded-search laws preserved all 241 existing
statements and proof bodies and kept each check within the original caps.
The check closure includes all pure Bend files. The value check also rejected
two scratch mutations, replacing the minimum over draws with a maximum and
accepting initial entry unconditionally. The independent kernel
requires Lean 4.34.0, which is unavailable on this host. The Rust
correspondence remains open.
