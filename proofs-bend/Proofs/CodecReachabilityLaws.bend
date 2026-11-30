import Base
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/Equality.bend as E
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Occupancy.bend as O
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as S
import ./CapFamily.bend as Caps

# 43. Codec reachability exclusions

# Guarantees: the scan finds a parent whenever an admitted board matches the supplied predicate and plays to the target.
# Why it matters: failing to find a parent excludes all such last drops, including row clears.
law codec_predecessor_scan_where_complete:
  for ~consider: @+target: G.Board -> @+parent: G.Board -> Bool
  for +cap: Nat
  for +parent: G.Board
  for +bag: U32
  for +piece: G.Piece
  for +move: P.AtlasMove
  for +child: G.State
  for +lines: Nat
  for +allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool}
  for keep: {consider(S.state_board(child), parent) == True{} : Bool}
  for +replay: {P.play_move(G.Turn{parent, bag, piece}, move) == G.Played{child, lines} : G.Outcome}
  {Reach.scan_where(~consider, cap, S.state_board(child), G.pieces()) == True{} : Bool}

# Guarantees: the scan finds a parent whenever a board admitted by the parent filter plays to the target.
# Why it matters: failing to find a parent excludes all such last drops, including row clears.
law codec_predecessor_scan_complete:
  for +cap: Nat
  for +parent: G.Board
  for +bag: U32
  for +piece: G.Piece
  for +move: P.AtlasMove
  for +child: G.State
  for +lines: Nat
  for +allowed: {Reach.parent_allowed(cap, parent) == True{} : Bool}
  for +replay: {P.play_move(G.Turn{parent, bag, piece}, move) == G.Played{child, lines} : G.Outcome}
  {Reach.scan(cap, S.state_board(child), G.pieces()) == True{} : Bool}

# Guarantees: a nonempty board without a parent in the full-height scan has no successful history from init.
# Why it matters: structural board IDs with this certificate can be excluded from the reachable set.
law codec_no_parent_unreachable:
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for different: {E.board_same(S.state_board(end), G.empty()) == False{} : Bool}
  for missing: {Reach.scan(20n, S.state_board(end), G.pieces()) == False{} : Bool}
  for history: H.GameHistory(records, G.init(), end)
  Empty

def record_next(record: H.PlayRecord) -> G.State:
  H.PlayRecord{piece, rotation, column, next, lines} = record
  next

# Each completed board used as a parent at a recorded step fits the cap.
def ParentsFit(+cap: Nat, +start: G.State, records: +List<H.PlayRecord>) -> Type:
  match records:
    case Nil{}: Unit
    case Con{first, tail}:
      {Reach.fits(cap, S.state_board(start)) == True{} : Bool} & ParentsFit(cap, record_next(first), tail)

# Guarantees: a nonempty board without a capped parent cannot end a history whose parents all fit that cap.
# Why it matters: a tighter cap excludes boards only for histories that carry its height invariant.
law codec_no_capped_parent_unreachable:
  for +cap: Nat
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for different: {E.board_same(S.state_board(end), G.empty()) == False{} : Bool}
  for missing: {Reach.scan(cap, S.state_board(end), G.pieces()) == False{} : Bool}
  for fits: ParentsFit(cap, G.init(), records)
  for history: H.GameHistory(records, G.init(), end)
  Empty

def BackwardClosed(~excluded: G.Board -> Bool) -> Type:
  @+parent: G.State -> @+piece: G.Piece -> @+rotation: G.Rotation -> @+column: Nat ->
  @+next: G.State -> @+lines: Nat ->
  @normalized: {G.full_rows(S.state_board(parent)) == 0 : U32} ->
  @live: {G.is_lost(S.state_board(parent)) == False{} : Bool} ->
  @bag: S.BagValid(S.state_bag(parent)) -> @packed: {O.packed(S.state_board(parent)) == True{} : Bool} ->
  @replay: {S.play_draw(G.draw(parent, piece), rotation, column) == G.Played{next, lines} : G.Outcome} ->
  @in_family: {excluded(S.state_board(next)) == True{} : Bool} ->
  {excluded(S.state_board(parent)) == True{} : Bool}

def escaping_parent(~excluded: G.Board -> Bool, +target: G.Board, +parent: G.Board) -> Bool:
  Reach.escaping_parent(~excluded, target, parent)

# For every target board in the family, the full-height scan finds no parent outside it.
def NoEscapingPredecessors(~excluded: G.Board -> Bool) -> Type:
  @+child: G.Board ->
  @in_family: {excluded(child) == True{} : Bool} ->
  {Reach.scan_where(~escaping_parent(~excluded), 20n, child, G.pieces()) == False{} : Bool}

def pair_family(~left: G.Board, ~right: G.Board) -> G.Board -> Bool:
  board => Reach.pair_member(left, right, board)

# Guarantees: if every excluded child has no scanned parent outside the family, the family is backward-closed under admitted plays.
# Why it matters: a generic scan exclusion can discharge the predecessor-closure premise of history avoidance.
law codec_no_escape_scan_backward_closed:
  for ~excluded: G.Board -> Bool
  for ~no_escape: NoEscapingPredecessors(~excluded)
  BackwardClosed(~excluded)

# Guarantees: two scan-negative facts establish no escaping predecessor for an exact two-board pair predicate.
# Why it matters: this generic reducer turns a universal family premise into exhaustive checks of its named members.
law codec_two_board_pair_scan_reduction:
  for ~left: G.Board
  for ~right: G.Board
  for base_missing: {Reach.scan_where(~escaping_parent(~pair_family(left, right)), 20n, left, G.pieces()) == False{} : Bool}
  for right_missing: {Reach.scan_where(~escaping_parent(~pair_family(left, right)), 20n, right, G.pieces()) == False{} : Bool}
  NoEscapingPredecessors(~pair_family(left, right))

# Guarantees: if the empty board lies outside a backward-closed family, every board reached from it lies outside the family.
# Why it matters: a board can be impossible even when it has legal local predecessors inside the same family.
law codec_game_history_avoids_closed_family:
  for ~excluded: G.Board -> Bool
  for ~closed: BackwardClosed(~excluded)
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for seed: {excluded(G.empty()) == False{} : Bool}
  for history: H.GameHistory(records, G.init(), end)
  {excluded(S.state_board(end)) == False{} : Bool}

# 51. Two-cap backward closure

# Guarantees: every successful full-height predecessor of the specified two-cap geometry has the same geometry, given normalized, live and packed parent invariants.
# Why it matters: isolated gapped caps exclude more layouts than a zero-predecessor test alone.
law codec_two_cap_geometry_backward_closed:
  for +pattern: Caps.Pattern
  BackwardClosed(~(board => Caps.member(pattern, board)))

# Guarantees: no successful game history from the actual empty board reaches any such two-cap geometry.
# Why it matters: the result certifies geometric exclusions for full-height play independently of the codec height cap.
law codec_two_cap_geometry_unreachable:
  for +pattern: Caps.Pattern
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for history: H.GameHistory(records, G.init(), end)
  {Caps.member(pattern, S.state_board(end)) == False{} : Bool}

# Guarantees: no successful history reaches the counted two-cap pattern with a solid cap, two holes at the other cap, and solid ordinary columns with even total height and an empty slot.
# Why it matters: dense prefix subtraction may use this exact structural subfamily of the backward-closed geometry.
law codec_counted_two_cap_unreachable:
  for +pattern: Caps.Pattern
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for history: H.GameHistory(records, G.init(), end)
  {Caps.counted_member(pattern, S.state_board(end)) == False{} : Bool}


# Guarantees: no successful history reaches the same isolated ceiling geometry when the caps have one hole each and the other cap's hole is strictly lower.
# Why it matters: the backward closure also rules out a family disjoint from the solid-cap pattern by its cap masks.
law codec_split_two_cap_unreachable:
  for +pattern: Caps.Pattern
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for history: H.GameHistory(records, G.init(), end)
  {Caps.split_member(pattern, S.state_board(end)) == False{} : Bool}

# Guarantees: the one-hole two-cap subfamily is unreachable from empty.
# Why it matters: the same geometry rules out solid-cap layouts in the full-height one-hole catalog.
law codec_one_hole_two_cap_unreachable:
  for +pattern: Caps.Pattern
  for +records: +List<H.PlayRecord>
  for +end: G.State
  for history: H.GameHistory(records, G.init(), end)
  {Caps.one_hole_member(pattern, S.state_board(end)) == False{} : Bool}
