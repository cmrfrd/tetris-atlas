import Base
import ../Tetris/Cells.bend as C
import ../Tetris/Game.bend as G
import ../Tetris/State.bend as R
import ../Tetris/History.bend as H
import ./FloorBarrier.bend as F

# 10. Potential and budgets

# Guarantees: a tagged hole below an existing cell cannot be filled directly
# by the landed tetromino, and its physical row cannot be cleared on that drop.
# Why it matters: a return must pay for clearing the cover or retain the hole.
law buried_gap_blocks_clear:
  for +board: G.Board
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +index: Nat
  for +row: Nat
  for inside: {Nat.is_lt(index,10n) == True{} : Bool}
  for live: {G.is_lost(board) == False{} : Bool}
  for missing: {C.cell(F.at(board,index),row) == False{} : Bool}
  for below: {Nat.is_lt(row,G.height(F.at(board,index))) == True{} : Bool}
  {C.cell(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),row) == False{} : Bool}

def ZeroClears(records: +List<H.PlayRecord>) -> Type:
  match records:
    case Nil{}: Unit
    case Con{H.PlayRecord{piece,rotation,column,next,lines}, rest}:
      {lines == 0n : Nat} & ZeroClears(rest)

# Guarantees: the same covered vacancy survives every successful clear-free prefix.
# Why it matters: a clean return from such a start must include a clear, even with spare piece cells.
law clear_free_retains_buried_gap:
  for +records: +List<H.PlayRecord>
  for +start: G.State
  for +end: G.State
  for +index: Nat
  for valid: R.BoardValid(R.state_board(start))
  for history: H.GameHistory(records,start,end)
  for no_clears: ZeroClears(records)
  for blocked: F.Blocked(F.at(R.state_board(start),index))
  F.Blocked(F.at(R.state_board(end),index))

def compacted_row(mask: U32, +row: Nat) -> Nat:
  Nat.sub(row,C.column_count(U32.and(mask,U32{C.low_mask(32n,row)})))

# Guarantees: a covered vacancy survives the drop and shifts down by
# exactly the number of cleared rows beneath it.
# Why it matters: earlier clears can move a geometric obstruction without removing it.
law buried_gap_after_clear:
  for +board: G.Board
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +index: Nat
  for +row: Nat
  for +inside: {Nat.is_lt(index,10n) == True{} : Bool}
  for within: {Nat.is_lt(row,32n) == True{} : Bool}
  for +live: {G.is_lost(board) == False{} : Bool}
  for +missing: {C.cell(F.at(board,index),row) == False{} : Bool}
  for +below: {Nat.is_lt(row,G.height(F.at(board,index))) == True{} : Bool}
  {C.cell(F.at(C.filter_board(G.merge(board,G.shape(piece,rotation),column),
      G.full_rows(G.merge(board,G.shape(piece,rotation),column))),index),
    compacted_row(G.full_rows(G.merge(board,G.shape(piece,rotation),column)),row)) == False{} : Bool}

# Guarantees: an actual successful placement carries the covered gap into
# the settled successor at the compacted row.
# Why it matters: a handoff proof can track the gap through game histories.
law successful_drop_retains_buried_gap:
  for +state: G.State
  for +piece: G.Piece
  for +rotation: G.Rotation
  for +column: Nat
  for +index: Nat
  for +row: Nat
  for +next: G.State
  for +lines: Nat
  for inside: {Nat.is_lt(index,10n) == True{} : Bool}
  for within: {Nat.is_lt(row,32n) == True{} : Bool}
  for valid: R.BoardValid(R.state_board(state))
  for missing: {C.cell(F.at(R.state_board(state),index),row) == False{} : Bool}
  for below: {Nat.is_lt(row,G.height(F.at(R.state_board(state),index))) == True{} : Bool}
  for accepted: {R.play_draw(G.draw(state,piece),rotation,column) == G.Played{next,lines} : G.Outcome}
  {C.cell(F.at(R.state_board(next),index),
    compacted_row(G.full_rows(G.merge(R.state_board(state),G.shape(piece,rotation),column)),row)) == False{} : Bool}
