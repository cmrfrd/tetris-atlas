import Base
import ../Tetris/Cells.bend as C
import ../Tetris/Game.bend as G
import ../Tetris/History.bend as H
import ../Tetris/State.bend as R
import ../Tetris/Placement.bend as P
import ./HandoffBarrierLaws.bend as Laws
import ./FloorBarrier.bend as F
import ./LandedSupport.bend as Support
import ./Merge.bend as Merge
import ./Occupancy.bend as O
import ../Tetris/Occupancy.bend as Occupancy

import ./Rows.bend as Rows
import ./FilterIndex.bend as Filter
import ./Budget.bend as Budget
import ./FullClear.bend as FullClear


import ./Count.bend as Count
import ./Arithmetic.bend as A
import ./GameHistory.bend as GameHistory
import ./InverseGrid.bend as Inverse
import ./PotentialHistory.bend as History

def absent(+board: G.Board, +sprite: G.Board, +index: Nat, +row: Nat,
  old: {C.cell(F.at(board,index),row) == False{} : Bool},
  fresh: {C.cell(F.at(sprite,index),row) == False{} : Bool}) ->
  {C.cell(F.at(P.or_board(board,sprite),index),row) == False{} : Bool}:
  %Equal.sym(U32,F.at(P.or_board(board,sprite),index),U32.or(F.at(board,index),F.at(sprite,index)),F.at_or(board,sprite,index)) :
    {C.cell(_,row) == False{} : Bool}
  %Equal.sym(Bool,C.cell(U32.or(F.at(board,index),F.at(sprite,index)),row),
    Bool.or(C.cell(F.at(board,index),row),C.cell(F.at(sprite,index),row)),O.cell_or(F.at(board,index),F.at(sprite,index),row)) :
    {_ == False{} : Bool}
  %Equal.sym(Bool,C.cell(F.at(board,index),row),False{},old) : {Bool.or(_,C.cell(F.at(sprite,index),row)) == False{} : Bool}
  fresh

def below_zero(row: Nat, inside: {Nat.is_lt(row,0n) == True{} : Bool}) -> Empty:
  match row:
    case 0n: A.false_true(inside)
    case 1n+n: A.false_true(inside)

def selected_full(+board: G.Board, +index: Nat, +row: Nat, all: Count.FullBits(board,row)) ->
  {Nat.is_lt(index,10n) == True{} : Bool} -> {C.cell(F.at(board,index),row) == True{} : Bool}:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n:
      (p0,_,_,_,_,_,_,_,_,_) = all
      inside => p0
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n:
      (_,p1,_,_,_,_,_,_,_,_) = all
      inside => p1
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n:
      (_,_,p2,_,_,_,_,_,_,_) = all
      inside => p2
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n:
      (_,_,_,p3,_,_,_,_,_,_) = all
      inside => p3
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n:
      (_,_,_,_,p4,_,_,_,_,_) = all
      inside => p4
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n:
      (_,_,_,_,_,p5,_,_,_,_) = all
      inside => p5
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n:
      (_,_,_,_,_,_,p6,_,_,_) = all
      inside => p6
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n:
      (_,_,_,_,_,_,_,p7,_,_) = all
      inside => p7
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n:
      (_,_,_,_,_,_,_,_,p8,_) = all
      inside => p8
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n:
      (_,_,_,_,_,_,_,_,_,p9) = all
      inside => p9
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+n:
      inside => Empty.absurd({C.cell(0,row) == True{} : Bool},below_zero(n,inside))

def missing_is_clear(+board: G.Board, +index: Nat, +row: Nat, bit: Bool,
  aligned: {C.full_at(board,row) == bit : Bool}, inside: {Nat.is_lt(index,10n) == True{} : Bool},
  miss: {C.cell(F.at(board,index),row) == False{} : Bool}) -> {bit == False{} : Bool}:
  match board bit:
    case _ False{}: {==}
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j} True{}:
      +cell = C.cell(F.at(G.Board{a,b,c,d,e,f,g,h,i,j},index),row)
      Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.trans(Bool,False{},cell,True{},
        Equal.sym(Bool,cell,False{},miss),
        selected_full(G.Board{a,b,c,d,e,f,g,h,i,j},index,row,
          Count.all_true(C.cell(a,row),C.cell(b,row),C.cell(c,row),C.cell(d,row),C.cell(e,row),C.cell(f,row),
            C.cell(g,row),C.cell(h,row),C.cell(i,row),C.cell(j,row),aligned),inside))))

def merged_missing(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +index: Nat, +row: Nat, live: {G.is_lost(board) == False{} : Bool},
  missing: {C.cell(F.at(board,index),row) == False{} : Bool},
  below: {Nat.is_lt(row,G.height(F.at(board,index))) == True{} : Bool}) ->
  {C.cell(F.at(G.merge(board,G.shape(piece,rotation),column),index),row) == False{} : Bool}:
  +shape = G.shape(piece,rotation)
  +sprite = P.sprite(board,shape,column)
  %Equal.sym(G.Board,G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)) :
    {C.cell(F.at(_,index),row) == False{} : Bool}
  absent(board,sprite,index,row,missing,
    Support.at(index,board,sprite,Support.actual(board,piece,rotation,column,live))(row,below))

def Laws.buried_gap_blocks_clear(board,piece,rotation,column,index,row,inside,live,missing,below):
  +placed = G.merge(board,G.shape(piece,rotation),column)
  Equal.trans(Bool,C.cell(G.full_rows(placed),row),C.full_at(placed,row),False{},
    Rows.exact(placed,row),missing_is_clear(placed,index,row,C.full_at(placed,row),{==},inside,
      merged_missing(board,piece,rotation,column,index,row,live,missing,below)))

def zero_result(+before: G.Board, +after: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +index: Nat, live: {G.is_lost(before) == False{} : Bool},
  result: {G.full_rows(G.merge(before,G.shape(piece,rotation),column)) == 0 : U32} &
    {after == G.merge(before,G.shape(piece,rotation),column) : G.Board},
  blocked: F.Blocked(F.at(before,index))) -> F.Blocked(F.at(after,index)):
  (mask, same) = result
  %Equal.sym(G.Board, after, G.merge(before,G.shape(piece,rotation),column), same) : F.Blocked(F.at(_,index))
  F.merge(before,piece,rotation,column,index,live,blocked)

def merge_blocked(+state: G.State, +next: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +index: Nat, normal: {G.full_rows(R.state_board(state)) == 0 : U32},
  live: {G.is_lost(R.state_board(state)) == False{} : Bool},
  accepted: {R.play_draw(G.draw(state,piece),rotation,column) == G.Played{next,0n} : G.Outcome},
  blocked: F.Blocked(F.at(R.state_board(state),index))) -> F.Blocked(F.at(R.state_board(next),index)):
  zero_result(R.state_board(state), R.state_board(next), piece,rotation,column,index,live,
    Inverse.successful_zero_clear(state,piece,rotation,column,next,normal,accepted),blocked)

def zero_step(+state: G.State, +next: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  +index: Nat, +lines: Nat, valid: R.BoardValid(R.state_board(state)), count: {lines == 0n : Nat},
  +accepted: {R.play_draw(G.draw(state,piece),rotation,column) == G.Played{next,lines} : G.Outcome},
  blocked: F.Blocked(F.at(R.state_board(state),index))) ->
  R.BoardValid(R.state_board(next)) & F.Blocked(F.at(R.state_board(next),index)):
  (+normal, +live) = valid
  kept = GameHistory.step(state,piece,rotation,column,next,lines,(normal,live),accepted)
  success = Equal.trans(G.Outcome,R.play_draw(G.draw(state,piece),rotation,column),G.Played{next,lines},G.Played{next,0n},
    accepted,Equal.cong(Nat,G.Outcome,n => G.Played{next,n},lines,0n,count))
  (History.next_valid(next,lines,R.state_board(state),kept),
    merge_blocked(state,next,piece,rotation,column,index,normal,live,success,blocked))

def next_prefix(+end: G.Board, +state: G.State, +index: Nat,
  checked: R.BoardValid(R.state_board(state)) & F.Blocked(F.at(R.state_board(state),index)),
  onward: R.BoardValid(R.state_board(state)) -> F.Blocked(F.at(R.state_board(state),index)) -> F.Blocked(F.at(end,index))) ->
  F.Blocked(F.at(end,index)):
  (valid, blocked) = checked
  onward(valid,blocked)

def Laws.clear_free_retains_buried_gap(records,start,end,index,valid,history,no_clears,blocked):
  match records:
    case Nil{}:
      %history : F.Blocked(F.at(R.state_board(_),index))
      blocked
    case Con{H.PlayRecord{piece,rotation,column,+next,lines},rest}:
      (accepted,tail) = history
      (count,zero_tail) = no_clears
      next_prefix(R.state_board(end),next,index,zero_step(start,next,piece,rotation,column,index,lines,valid,count,accepted,blocked),
        next_valid => next_blocked => Laws.clear_free_retains_buried_gap(rest,next,end,index,next_valid,tail,zero_tail,next_blocked))

def filter_at(+board: G.Board, +mask: U32, index: Nat) ->
  {Nat.is_lt(index,10n) == True{} : Bool} ->
  {F.at(C.filter_board(board,mask),index) == C.filter_column(F.at(board,index),mask) : U32}:
  match board index:
    case G.Board{a,b,c,d,e,f,g,h,i,j} 0n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 1n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 2n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 3n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 4n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 5n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 6n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 7n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 8n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 9n: inside => {==}
    case G.Board{a,b,c,d,e,f,g,h,i,j} 10n+n: inside => Empty.absurd({0 == C.filter_column(0,mask) : U32},below_zero(n,inside))

def compacted_missing(+column: U32, +mask: U32, +row: Nat, +within: {Nat.is_lt(row,32n) == True{} : Bool},
  retained: {C.cell(mask,row) == False{} : Bool}, missing: {C.cell(column,row) == False{} : Bool}) ->
  {C.cell(C.filter_column(column,mask),Laws.compacted_row(mask,row)) == False{} : Bool}:
  match column mask:
    case U32{+word} U32{+rows}:
      +at = Filter.rank(32n,rows,row)
      +clears_below = C.count(32n,Word.and(32n,rows,C.low_mask(32n,row)))
      +split = Filter.rank_count(32n,rows,row,within)
      +difference = Equal.cong(Nat,Nat,r => Nat.sub(r,clears_below),Nat.add(at,clears_below),row,split)
      +position = Equal.trans(Nat,Nat.sub(row,clears_below),Nat.sub(Nat.add(at,clears_below),clears_below),at,
        Equal.sym(Nat,Nat.sub(Nat.add(at,clears_below),clears_below),Nat.sub(row,clears_below),difference),
        A.subtract_added(at,clears_below))
      %Equal.sym(Nat,Laws.compacted_row(U32{rows},row),at,position) : {C.cell(C.filter_column(U32{word},U32{rows}),_) == False{} : Bool}
      Equal.trans(Bool,C.bit(32n,C.filter(32n,word,rows),at),C.cell(U32{word},row),False{},
        Filter.rank_bit(32n,word,rows,row,within,retained),missing)

def Laws.buried_gap_after_clear(board,piece,rotation,column,index,row,inside,within,live,missing,below):
  +placed = G.merge(board,G.shape(piece,rotation),column)
  +mask = G.full_rows(placed)
  %Equal.sym(U32,F.at(C.filter_board(placed,mask),index),C.filter_column(F.at(placed,index),mask),filter_at(placed,mask,index,inside)) :
    {C.cell(_,Laws.compacted_row(mask,row)) == False{} : Bool}
  compacted_missing(F.at(placed,index),mask,row,within,
    Laws.buried_gap_blocks_clear(board,piece,rotation,column,index,row,inside,live,missing,below),
    merged_missing(board,piece,rotation,column,index,row,live,missing,below))

def filter_result(+board: G.Board, +mask: U32, cleared: G.Board & Nat,
  proof: FullClear.Complete(board,mask,0n,cleared)) ->
  {Occupancy.result(cleared) == C.filter_board(board,mask) : G.Board}:
  match cleared:
    case (next,lines):
      (valid,exact,count,balance) = proof
      exact

def exact_landing_filter(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  normal: {G.full_rows(board) == 0 : U32}) ->
  {Inverse.exact_clear_board(board,piece,rotation,column) ==
    C.filter_board(G.merge(board,G.shape(piece,rotation),column),G.full_rows(G.merge(board,G.shape(piece,rotation),column))) : G.Board}:
  +placed = G.merge(board,G.shape(piece,rotation),column)
  +mask = G.full_rows(placed)
  filter_result(placed,mask,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),Budget.clear_exact(board,G.shape(piece,rotation),column,normal))

def landed_board(+actual: G.Board, +compact: G.Board, +target: G.Board, +lines: Nat, +count: Nat,
  facts: {actual == compact : G.Board} & {lines == count : Nat}, filtered: {compact == target : G.Board}) ->
  {actual == target : G.Board}:
  (exact,unused) = facts
  Equal.trans(G.Board,actual,compact,target,exact,filtered)

def success_board(+state: G.State, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  +normal: {G.full_rows(R.state_board(state)) == 0 : U32},
  accepted: {R.play_draw(G.draw(state,piece),rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {R.state_board(next) == C.filter_board(G.merge(R.state_board(state),G.shape(piece,rotation),column),
    G.full_rows(G.merge(R.state_board(state),G.shape(piece,rotation),column))) : G.Board}:
  +original = R.state_board(state)
  +placed = G.merge(original,G.shape(piece,rotation),column)
  landed_board(R.state_board(next),Inverse.exact_clear_board(original,piece,rotation,column),
    C.filter_board(placed,G.full_rows(placed)),lines,Inverse.exact_clear_lines(original,piece,rotation,column),
    Inverse.successful_draw_clear_exact(state,piece,rotation,column,next,lines,normal,accepted),
    exact_landing_filter(original,piece,rotation,column,normal))

def Laws.successful_drop_retains_buried_gap(state,piece,rotation,column,index,row,next,lines,inside,within,valid,missing,below,accepted):
  (+normal,+live) = valid
  +board = R.state_board(state)
  +mask = G.full_rows(G.merge(board,G.shape(piece,rotation),column))
  +placed = G.merge(board,G.shape(piece,rotation),column)
  %Equal.sym(G.Board,R.state_board(next),C.filter_board(placed,mask),
    success_board(state,piece,rotation,column,next,lines,normal,accepted)) :
    {C.cell(F.at(_,index),Laws.compacted_row(mask,row)) == False{} : Bool}
  Laws.buried_gap_after_clear(board,piece,rotation,column,index,row,inside,within,live,missing,below)
