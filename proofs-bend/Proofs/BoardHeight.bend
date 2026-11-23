import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Solid.bend as S
import ../Rules/Occupancy.bend as O
import ../Rules/Return.bend as R
import ../Rules/State.bend as State
import ../Rules/Placement.bend as P
import ./Height.bend as Height
import ./Occupancy.bend as Occupancy
import ./OccupancyDrop.bend as Drop
import ./Arithmetic.bend as A
import ./Count.bend as Count
import ./FullClear.bend as FullClear
import ./Support.bend as Support
import ./BoundaryKey.bend as BoundaryKey
import ./PotentialCount.bend as NatBounds
import ./History.bend as HistoryArithmetic
import ./Shift.bend as Shift
import ./Merge.bend as Merge

# Height commutes with OR as maximum, including every raw overflow bit.
def cons_max(+a: Bool, +b: Bool, +ha: Nat, +hb: Nat) ->
  {C.height_cons(Bool.or(a,b),Nat.max(ha,hb)) == Nat.max(C.height_cons(a,ha),C.height_cons(b,hb)) : Nat}:
  match a b ha hb:
    case False{} False{} 0n 0n: {==}
    case False{} True{} 0n 0n: {==}
    case True{} False{} 0n 0n: {==}
    case True{} True{} 0n 0n: {==}
    case False{} False{} 0n 1n+p: {==}
    case False{} True{} 0n 1n+p: {==}
    case True{} False{} 0n 1n+p: {==}
    case True{} True{} 0n 1n+p: {==}
    case False{} False{} 1n+p 0n: {==}
    case False{} True{} 1n+p 0n: {==}
    case True{} False{} 1n+p 0n: {==}
    case True{} True{} 1n+p 0n: {==}
    case av bv 1n+p 1n+q: {==}

def word_or(+n: Nat, +a: Word(n), +b: Word(n)) ->
  {C.height(n,Word.or(n,a,b)) == Nat.max(C.height(n,a),C.height(n,b)) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match a b:
        case WCon{+ah,+at} WCon{+bh,+bt}:
          Equal.trans(Nat,C.height_cons(Bool.or(ah,bh),C.height(p,Word.or(p,at,bt))),
            C.height_cons(Bool.or(ah,bh),Nat.max(C.height(p,at),C.height(p,bt))),
            Nat.max(C.height_cons(ah,C.height(p,at)),C.height_cons(bh,C.height(p,bt))),
            Equal.cong(Nat,Nat,value => C.height_cons(Bool.or(ah,bh),value),C.height(p,Word.or(p,at,bt)),
              Nat.max(C.height(p,at),C.height(p,bt)),word_or(p,at,bt)),cons_max(ah,bh,C.height(p,at),C.height(p,bt)))

def column_or(+a: U32, +b: U32) -> {G.height(U32.or(a,b)) == Nat.max(G.height(a),G.height(b)) : Nat}:
  match a b:
    case U32{+aw} U32{+bw}:
      %Equal.sym(Nat,G.height(U32.or(U32{aw},U32{bw})),C.column_height(U32.or(U32{aw},U32{bw})),Height.exact(U32.or(U32{aw},U32{bw}))) :
        {_ == Nat.max(G.height(U32{aw}),G.height(U32{bw})) : Nat}
      %Equal.sym(Nat,G.height(U32{aw}),C.column_height(U32{aw}),Height.exact(U32{aw})) :
        {C.column_height(U32.or(U32{aw},U32{bw})) == Nat.max(_,G.height(U32{bw})) : Nat}
      %Equal.sym(Nat,G.height(U32{bw}),C.column_height(U32{bw}),Height.exact(U32{bw})) :
        {C.column_height(U32.or(U32{aw},U32{bw})) == Nat.max(C.column_height(U32{aw}),_) : Nat}
      word_or(32n,aw,bw)

def max_assoc(+a: Nat, +b: Nat, +c: Nat) -> {Nat.max(Nat.max(a,b),c) == Nat.max(a,Nat.max(b,c)) : Nat}:
  match a b c:
    case 0n bv cv: {==}
    case 1n+p 0n cv: {==}
    case 1n+p 1n+q 0n: {==}
    case 1n+p 1n+q 1n+r:
      Equal.cong(Nat,Nat,value => 1n+value,Nat.max(Nat.max(p,q),r),Nat.max(p,Nat.max(q,r)),max_assoc(p,q,r))

def max_fold(values: +List<Nat>, acc: Nat) -> Nat:
  match values:
    case Nil{}: acc
    case Con{head,tail}: max_fold(tail,Nat.max(acc,head))

def heights(columns: +List<U32>) -> +List<Nat>:
  match columns:
    case Nil{}: []
    case Con{head,tail}: Con{G.height(head),heights(tail)}

def fold_or(+columns: +List<U32>, +acc: U32) ->
  {G.height(Occupancy.or_fold(columns,acc)) == max_fold(heights(columns),G.height(acc)) : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.trans(Nat,G.height(Occupancy.or_fold(tail,U32.or(acc,head))),max_fold(heights(tail),G.height(U32.or(acc,head))),
        max_fold(heights(tail),Nat.max(G.height(acc),G.height(head))),fold_or(tail,U32.or(acc,head)),
        Equal.cong(Nat,Nat,value => max_fold(heights(tail),value),G.height(U32.or(acc,head)),Nat.max(G.height(acc),G.height(head)),column_or(acc,head)))

def balanced4(a: Nat, b: Nat, c: Nat, d: Nat) -> Nat:
  Nat.max(Nat.max(a,b),Nat.max(c,d))

def balanced10(a: Nat, b: Nat, c: Nat, d: Nat, e: Nat, f: Nat, g: Nat, h: Nat, i: Nat, j: Nat) -> Nat:
  Nat.max(Nat.max(balanced4(a,b,c,d),balanced4(e,f,g,h)),Nat.max(i,j))

def balance10(+a: Nat, +b: Nat, +c: Nat, +d: Nat, +e: Nat, +f: Nat, +g: Nat, +h: Nat, +i: Nat, +j: Nat) ->
  {max_fold([b,c,d,e,f,g,h,i,j],a) == balanced10(a,b,c,d,e,f,g,h,i,j) : Nat}:
  +left = balanced4(a,b,c,d)
  +ef = Nat.max(e,f)
  +gh = Nat.max(g,h)
  +left8 = Nat.max(left,Nat.max(ef,gh))
  %max_assoc(left8,i,j) : {max_fold([b,c,d,e,f,g,h,i,j],a) == _ : Nat}
  %max_assoc(left,ef,gh) : {max_fold([b,c,d,e,f,g,h,i,j],a) == Nat.max(Nat.max(_,i),j) : Nat}
  %max_assoc(left,e,f) : {max_fold([b,c,d,e,f,g,h,i,j],a) == Nat.max(Nat.max(Nat.max(_,gh),i),j) : Nat}
  %max_assoc(Nat.max(Nat.max(left,e),f),g,h) : {max_fold([b,c,d,e,f,g,h,i,j],a) == Nat.max(Nat.max(_,i),j) : Nat}
  %max_assoc(Nat.max(a,b),c,d) :
    {max_fold([b,c,d,e,f,g,h,i,j],a) == Nat.max(Nat.max(Nat.max(Nat.max(Nat.max(Nat.max(_,e),f),g),h),i),j) : Nat}
  {==}

def exact(+board: G.Board) -> {G.height(O.rows(board)) == R.board_height(board) : Nat}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      Equal.trans(Nat,G.height(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j})),max_fold(heights([b,c,d,e,f,g,h,i,j]),G.height(a)),
        R.board_height(G.Board{a,b,c,d,e,f,g,h,i,j}),fold_or([b,c,d,e,f,g,h,i,j],a),
        balance10(G.height(a),G.height(b),G.height(c),G.height(d),G.height(e),G.height(f),G.height(g),G.height(h),G.height(i),G.height(j)))

def zero_count(+n: Nat, +word: Word(n), zero: {S.zero_bits(n,word) == True{} : Bool}) -> {C.count(n,word) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: zero_count(p,tail,zero)
        case WCon{True{},tail}: Empty.absurd({C.count(1n+p,WCon{True{},tail}) == 0n : Nat},A.false_true(zero))

def true_height(+height: Nat) -> {C.height_cons(True{},height) == 1n+height : Nat}:
  match height:
    case 0n: {==}
    case 1n+p: {==}

def prefix_count(+n: Nat, +word: Word(n), +packed: {S.prefix_bits(n,word) == True{} : Bool}) -> {C.height(n,word) == C.count(n,word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.trans(Nat,C.height_cons(False{},C.height(p,tail)),0n,C.count(p,tail),
            Equal.cong(Nat,Nat,value => C.height_cons(False{},value),C.height(p,tail),0n,Drop.zero_height(p,tail,packed)),
            Equal.sym(Nat,C.count(p,tail),0n,zero_count(p,tail,packed)))
        case WCon{True{},+tail}:
          Equal.trans(Nat,C.height_cons(True{},C.height(p,tail)),1n+C.height(p,tail),1n+C.count(p,tail),true_height(C.height(p,tail)),
            Equal.cong(Nat,Nat,value => 1n+value,C.height(p,tail),C.count(p,tail),prefix_count(p,tail,packed)))

def packed_count(+column: U32, packed: {S.column_prefix(column) == True{} : Bool}) -> {G.height(column) == C.column_count(column) : Nat}:
  match column:
    case U32{+word}:
      Equal.trans(Nat,G.height(U32{word}),C.column_height(U32{word}),C.column_count(U32{word}),Height.exact(U32{word}),prefix_count(32n,word,packed))

def at_true(+columns: +List<U32>, +row: Nat) -> {Occupancy.at_fold(columns,row,True{}) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{head,tail}: at_true(tail,row)

def occupied_from_bits(+board: G.Board, +row: Nat, full: Count.FullBits(board,row)) -> {C.cell(O.rows(board),row) == True{} : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      match full:
        case (pa,pb,pc,pd,pe,pf,pg,ph,pi,pj):
          Equal.trans(Bool,C.cell(O.rows(G.Board{a,b,c,d,e,f,g,h,i,j}),row),O.at(G.Board{a,b,c,d,e,f,g,h,i,j},row),True{},
            Occupancy.exact(G.Board{a,b,c,d,e,f,g,h,i,j},row),
            Equal.trans(Bool,O.at(G.Board{a,b,c,d,e,f,g,h,i,j},row),Occupancy.at_fold([b,c,d,e,f,g,h,i,j],row,True{}),True{},
              Equal.cong(Bool,Bool,value => Occupancy.at_fold([b,c,d,e,f,g,h,i,j],row,value),C.cell(a,row),True{},pa),at_true([b,c,d,e,f,g,h,i,j],row)))

def full_occupied(+board: G.Board, +row: Nat, full: {C.full_at(board,row) == True{} : Bool}) -> {C.cell(O.rows(board),row) == True{} : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      occupied_from_bits(G.Board{a,b,c,d,e,f,g,h,i,j},row,
        Count.all_true(C.cell(a,row),C.cell(b,row),C.cell(c,row),C.cell(d,row),C.cell(e,row),C.cell(f,row),C.cell(g,row),C.cell(h,row),C.cell(i,row),C.cell(j,row),full))

def collapse_height(+board: G.Board, +row: Nat, +packed: {O.packed(board) == True{} : Bool},
  full: {C.full_at(board,row) == True{} : Bool}) ->
  {1n+R.board_height(G.collapse(board,U32.sub(U32.shln(1,row),1))) == R.board_height(board) : Nat}:
  +keep = U32.sub(U32.shln(1,row),1)
  +after = G.collapse(board,keep)
  %exact(after) : {1n+_ == R.board_height(board) : Nat}
  %exact(board) : {1n+G.height(O.rows(after)) == _ : Nat}
  %Equal.sym(Nat,G.height(O.rows(after)),C.column_count(O.rows(after)),packed_count(O.rows(after),Occupancy.packed_collapse(board,row,packed))) :
    {1n+_ == G.height(O.rows(board)) : Nat}
  %Equal.sym(Nat,G.height(O.rows(board)),C.column_count(O.rows(board)),packed_count(O.rows(board),packed)) :
    {1n+C.column_count(O.rows(after)) == _ : Nat}
  %Equal.sym(U32,O.rows(after),G.collapse_col(O.rows(board),keep),Occupancy.collapsed(board,row)) :
    {1n+C.column_count(_) == C.column_count(O.rows(board)) : Nat}
  Count.column_full_succ(O.rows(board),row,full_occupied(board,row,full))

def ClearBalance(+before: Nat, +offset: Nat, cleared: G.Board & Nat) -> Type:
  (board,count) = cleared
  {Nat.add(R.board_height(board),count) == Nat.add(before,offset) : Nat}

def clear_lift(+before: Nat, +next: Nat, +offset: Nat, cleared: G.Board & Nat,
  child: ClearBalance(next,1n+offset,cleared), step: {1n+next == before : Nat}) -> ClearBalance(before,offset,cleared):
  match cleared:
    case (+board,+count):
      Equal.trans(Nat,Nat.add(R.board_height(board),count),Nat.add(next,1n+offset),Nat.add(before,offset),child,
        Equal.trans(Nat,Nat.add(next,1n+offset),Nat.add(1n+next,offset),Nat.add(before,offset),A.add_succ(next,offset),
          Equal.cong(Nat,Nat,value => Nat.add(value,offset),1n+next,before,step)))

def clear_height(+fuel: Nat, +mask: U32, +board: G.Board, +offset: Nat, done: Bool,
  zero: {U32.is_zero(mask) == done : Bool}, +sync: {G.full_rows(board) == mask : U32},
  +packed: {O.packed(board) == True{} : Bool}) -> ClearBalance(R.board_height(board),offset,G.clear(fuel,mask,board,offset,done)):
  match fuel done:
    case 0n _: {==}
    case 1n+p True{}: {==}
    case 1n+p False{}:
      +row = U32.ctz(mask)
      +keep = U32.sub(U32.shln(1,row),1)
      +next = G.collapse_col(mask,keep)
      +after = G.collapse(board,keep)
      clear_lift(R.board_height(board),R.board_height(after),offset,G.clear(p,next,after,1n+offset,U32.is_zero(next)),
        clear_height(p,next,after,1n+offset,U32.is_zero(next),{==},FullClear.next_sync(board,mask,sync),Occupancy.packed_collapse(board,row,packed)),
        collapse_height(board,row,packed,FullClear.chosen_full(board,mask,zero,sync)))

def clear_projected(+before: Nat, +offset: Nat, cleared: G.Board & Nat, balance: ClearBalance(before,offset,cleared)) ->
  {Nat.add(R.board_height(O.result(cleared)),State.lines(cleared)) == Nat.add(before,offset) : Nat}:
  match cleared:
    case (board,count): balance

def clear_actual(+fuel: Nat, +board: G.Board, packed: {O.packed(board) == True{} : Bool}) ->
  {Nat.add(R.board_height(O.result(G.clear(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board))))),
    State.lines(G.clear(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board))))) == R.board_height(board) : Nat}:
  %A.add_zero(R.board_height(board)) :
    {Nat.add(R.board_height(O.result(G.clear(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board))))),
      State.lines(G.clear(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board))))) == _ : Nat}
  clear_projected(R.board_height(board),0n,G.clear(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board))),
    clear_height(fuel,G.full_rows(board),board,0n,U32.is_zero(G.full_rows(board)),{==},{==},packed))

def low_height(+n: Nat, +size: Nat) -> {Nat.is_le(C.height(n,C.low_mask(n,size)),size) == True{} : Bool}:
  match n size:
    case 0n value: A.zero_le(value)
    case 1n+p 0n:
      %Equal.sym(Nat,C.height(1n+p,Word.zero(1n+p)),0n,BoundaryKey.height_zero(1n+p)) : {Nat.is_le(_,0n) == True{} : Bool}
      {==}
    case 1n+p 1n+r:
      BoundaryKey.cons_bound(True{},C.height(p,C.low_mask(p,r)),r,low_height(p,r))

def span_height(+n: Nat, +start: Nat, +size: Nat) ->
  {Nat.is_le(C.height(n,Drop.span(n,start,size)),Nat.add(start,size)) == True{} : Bool}:
  match n start:
    case 0n value: A.zero_le(Nat.add(value,size))
    case 1n+p 0n: low_height(1n+p,size)
    case 1n+p 1n+r:
      BoundaryKey.cons_bound(False{},C.height(p,Drop.span(p,r,size)),Nat.add(r,size),span_height(p,r,size))

def native_span_height(+start: Nat, +size: Nat) ->
  {Nat.is_le(G.height(U32{Drop.span(32n,start,size)}),Nat.add(start,size)) == True{} : Bool}:
  A.le_left(C.column_height(U32{Drop.span(32n,start,size)}),G.height(U32{Drop.span(32n,start,size)}),Nat.add(start,size),
    Equal.sym(Nat,G.height(U32{Drop.span(32n,start,size)}),C.column_height(U32{Drop.span(32n,start,size)}),Height.exact(U32{Drop.span(32n,start,size)})),span_height(32n,start,size))

def canonical_size(+piece: G.Piece, +rotation: G.Rotation) ->
  {Nat.is_le(Nat.sub(32n,P.empty_shift(G.shape(piece,rotation))),4n) == True{} : Bool}:
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def sprite_height(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {Nat.is_le(G.height(O.rows(P.sprite_board(G.shape(piece,rotation),column,P.landing_shift(G.read_window(column,board),G.shape(piece,rotation))))),Nat.add(G.height(O.rows(board)),4n)) == True{} : Bool}:
  +shape = G.shape(piece,rotation)
  +window = G.read_window(column,board)
  +shift = P.landing_shift(window,shape)
  +base = P.empty_shift(shape)
  +size = Nat.sub(32n,base)
  +start = Nat.sub(base,shift)
  +height = G.height(O.rows(board))
  %Equal.sym(U32,O.rows(P.sprite_board(shape,column,shift)),U32{Drop.span(32n,start,size)},Drop.sprite_span(piece,rotation,column,shift,fits,Shift.upper(window,shape))) :
    {Nat.is_le(G.height(_),Nat.add(height,4n)) == True{} : Bool}
  A.le_trans(G.height(U32{Drop.span(32n,start,size)}),Nat.add(start,size),Nat.add(height,4n),native_span_height(start,size),
    NatBounds.add_both(start,height,size,4n,
      Drop.sub_flip(base,height,shift,Drop.lower_window(window,shape,height,Drop.window_bounds(column,board,height,Drop.board_bounds(board)))),
      canonical_size(piece,rotation)))

def union_bounds(+old: U32, +added: U32,
  extra: {Nat.is_le(G.height(added),Nat.add(G.height(old),4n)) == True{} : Bool}) ->
  {Nat.is_le(G.height(old),G.height(U32.or(old,added))) == True{} : Bool} &
  {Nat.is_le(G.height(U32.or(old,added)),Nat.add(G.height(old),4n)) == True{} : Bool}:
  (Drop.column_height_left(old,added),
   A.le_left(Nat.max(G.height(old),G.height(added)),G.height(U32.or(old,added)),Nat.add(G.height(old),4n),
     Equal.sym(Nat,G.height(U32.or(old,added)),Nat.max(G.height(old),G.height(added)),column_or(old,added)),
     BoundaryKey.max_bound(G.height(old),G.height(added),Nat.add(G.height(old),4n),HistoryArithmetic.le_add(G.height(old),4n),extra)))

def merge_mask_bounds(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {Nat.is_le(G.height(O.rows(board)),G.height(O.rows(G.merge(board,G.shape(piece,rotation),column)))) == True{} : Bool} &
  {Nat.is_le(G.height(O.rows(G.merge(board,G.shape(piece,rotation),column))),Nat.add(G.height(O.rows(board)),4n)) == True{} : Bool}:
  +shape = G.shape(piece,rotation)
  +shift = P.landing_shift(G.read_window(column,board),shape)
  +sprite = P.sprite_board(shape,column,shift)
  +height = G.height(O.rows(board))
  %Equal.sym(G.Board,G.merge(board,shape,column),P.or_board(board,sprite),Merge.actual(board,shape,column)) :
    {Nat.is_le(height,G.height(O.rows(_))) == True{} : Bool} & {Nat.is_le(G.height(O.rows(_)),Nat.add(height,4n)) == True{} : Bool}
  %Equal.sym(U32,O.rows(P.or_board(board,sprite)),U32.or(O.rows(board),O.rows(sprite)),Drop.rows_union(board,sprite)) :
    {Nat.is_le(height,G.height(_)) == True{} : Bool} & {Nat.is_le(G.height(_),Nat.add(height,4n)) == True{} : Bool}
  union_bounds(O.rows(board),O.rows(sprite),sprite_height(board,piece,rotation,column,fits))

def merge_bounds(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  {Nat.is_le(R.board_height(board),R.board_height(G.merge(board,G.shape(piece,rotation),column))) == True{} : Bool} &
  {Nat.is_le(R.board_height(G.merge(board,G.shape(piece,rotation),column)),Nat.add(R.board_height(board),4n)) == True{} : Bool}:
  +merged = G.merge(board,G.shape(piece,rotation),column)
  %exact(board) : {Nat.is_le(_,R.board_height(merged)) == True{} : Bool} & {Nat.is_le(R.board_height(merged),Nat.add(_,4n)) == True{} : Bool}
  %exact(merged) : {Nat.is_le(G.height(O.rows(board)),_) == True{} : Bool} & {Nat.is_le(_,Nat.add(G.height(O.rows(board)),4n)) == True{} : Bool}
  merge_mask_bounds(board,piece,rotation,column,fits)

# Failures have no successor; successful results retain clearing-adjusted bounds.
def OutcomeHeight(+before: Nat, outcome: G.Outcome) -> Type:
  match outcome:
    case G.Invalid{}: Unit
    case G.TopOut{}: Unit
    case G.Played{G.State{board,remaining},lines}:
      {Nat.is_le(before,Nat.add(R.board_height(board),lines)) == True{} : Bool} &
      {Nat.is_le(Nat.add(R.board_height(board),lines),Nat.add(before,4n)) == True{} : Bool}

def finish_if(+before: Nat, +merged: Nat, +board: G.Board, remaining: U32, +count: Nat, lost: Bool,
  balance: {Nat.add(R.board_height(board),count) == merged : Nat},
  bounds: {Nat.is_le(before,merged) == True{} : Bool} & {Nat.is_le(merged,Nat.add(before,4n)) == True{} : Bool}) ->
  OutcomeHeight(before,G.finish_if(board,remaining,count,lost)):
  match lost:
    case True{}: Unit{}
    case False{}:
      %Equal.sym(Nat,Nat.add(R.board_height(board),count),merged,balance) :
        {Nat.is_le(before,_) == True{} : Bool} & {Nat.is_le(_,Nat.add(before,4n)) == True{} : Bool}
      bounds

def finish(+before: Nat, +merged: Nat, remaining: U32, cleared: G.Board & Nat,
  balance: {Nat.add(R.board_height(O.result(cleared)),State.lines(cleared)) == merged : Nat},
  bounds: {Nat.is_le(before,merged) == True{} : Bool} & {Nat.is_le(merged,Nat.add(before,4n)) == True{} : Bool}) ->
  OutcomeHeight(before,G.finish(remaining,cleared)):
  match cleared:
    case (+board,+count): finish_if(before,merged,board,remaining,count,G.is_lost(board),balance,bounds)

def MergedFacts(+board: G.Board, +shape: G.Shape, +column: Nat) -> Type:
  {O.packed(G.merge(board,shape,column)) == True{} : Bool} &
  {Nat.is_le(R.board_height(board),R.board_height(G.merge(board,shape,column))) == True{} : Bool} &
  {Nat.is_le(R.board_height(G.merge(board,shape,column)),Nat.add(R.board_height(board),4n)) == True{} : Bool}

def play_finish(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, facts: MergedFacts(board,shape,column)) ->
  OutcomeHeight(R.board_height(board),G.play_if(board,remaining,shape,column,True{})):
  match facts:
    case (packed,lower,upper):
      +placed = G.merge(board,shape,column)
      +mask = G.full_rows(placed)
      finish(R.board_height(board),R.board_height(placed),remaining,G.clear(4n,mask,placed,0n,U32.is_zero(mask)),
        clear_actual(4n,placed,packed),(lower,upper))

def FactsWhenFits(+board: G.Board, +shape: G.Shape, +column: Nat) -> Type:
  {Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) == True{} : Bool} -> MergedFacts(board,shape,column)

def play_if(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, valid: Bool,
  facts: FactsWhenFits(board,shape,column), aligned: {valid == Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))) : Bool}) ->
  OutcomeHeight(R.board_height(board),G.play_if(board,remaining,shape,column,valid)):
  match valid:
    case False{}: Unit{}
    case True{}:
      play_finish(board,remaining,shape,column,facts(Equal.sym(Bool,True{},Nat.is_le(column,Nat.sub(10n,P.shape_width(shape))),aligned)))

def play_shape(+board: G.Board, remaining: U32, +shape: G.Shape, +column: Nat, facts: FactsWhenFits(board,shape,column)) ->
  OutcomeHeight(R.board_height(board),G.play_shape(board,remaining,shape,column)):
  match shape:
    case G.Shape{a,b,c,d,+width}:
      play_if(board,remaining,G.Shape{a,b,c,d,width},column,Nat.is_le(column,Nat.sub(10n,width)),facts,{==})

def canonical_facts(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  packed: {O.packed(board) == True{} : Bool}, +fits: {Nat.is_le(column,Nat.sub(10n,P.shape_width(G.shape(piece,rotation)))) == True{} : Bool}) ->
  MergedFacts(board,G.shape(piece,rotation),column):
  (Drop.packed_merge(board,piece,rotation,column,packed,fits),merge_bounds(board,piece,rotation,column,fits))

def play(+board: G.Board, remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat,
  packed: {O.packed(board) == True{} : Bool}) -> OutcomeHeight(R.board_height(board),G.play(G.Turn{board,remaining,piece},rotation,column)):
  play_shape(board,remaining,G.shape(piece,rotation),column,fits => canonical_facts(board,piece,rotation,column,packed,fits))

def transfer(+before: Nat, +outcome: G.Outcome, +next: G.State, +lines: Nat,
  accepted: {outcome == G.Played{next,lines} : G.Outcome}, bounds: OutcomeHeight(before,outcome)) ->
  {Nat.is_le(before,Nat.add(R.board_height(State.state_board(next)),lines)) == True{} : Bool} &
  {Nat.is_le(Nat.add(R.board_height(State.state_board(next)),lines),Nat.add(before,4n)) == True{} : Bool}:
  match next:
    case G.State{board,remaining}:
      %accepted : OutcomeHeight(before,_)
      bounds

def successful(+board: G.Board, +remaining: U32, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, +next: G.State, +lines: Nat,
  packed: {O.packed(board) == True{} : Bool},
  accepted: {G.play(G.Turn{board,remaining,piece},rotation,column) == G.Played{next,lines} : G.Outcome}) ->
  {Nat.is_le(R.board_height(board),Nat.add(R.board_height(State.state_board(next)),lines)) == True{} : Bool} &
  {Nat.is_le(Nat.add(R.board_height(State.state_board(next)),lines),Nat.add(R.board_height(board),4n)) == True{} : Bool}:
  transfer(R.board_height(board),G.play(G.Turn{board,remaining,piece},rotation,column),next,lines,accepted,play(board,remaining,piece,rotation,column,packed))
