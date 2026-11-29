import Base
import ../Tetris/CodecReachability.bend as Reach
import ../Tetris/Equality.bend as E
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/Policy.bend as P
import ../Tetris/State.bend as S

# 43. Codec reachability exclusions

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
