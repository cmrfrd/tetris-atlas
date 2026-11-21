import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Potential.bend as P
import ./Solid.bend as Solid
import ./Arithmetic.bend as A
import ./Collapse.bend as Collapse
import ./Count.bend as Count
import ./Bits.bend as Bits
import ./Mask.bend as Mask
import ./Algebra.bend as Algebra
import ./FullClear.bend as FullClear
import ./Equality.bend as Equality
import ../Rules/Solid.bend as SolidSpec

def overhang_bits(+n: Nat, +word: Word(n)) ->
  {Word.and(n,word,Word.inc(n,word)) == P.overhang_bits(n,word) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,tail,tail),tail,Solid.and_self(p,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,tail,Word.inc(p,tail)),P.overhang_bits(p,tail),overhang_bits(p,tail))

def overhang(+column: U32) -> {P.overhang(column) == P.overhang_spec(column) : U32}:
  match column:
    case U32{word}:
      Equal.cong(Word(32n),U32,value => U32{value},Word.and(32n,word,Word.inc(32n,word)),
        P.overhang_bits(32n,word),overhang_bits(32n,word))

def overhang_pad(+n: Nat, +word: Word(n)) ->
  {P.overhang_bits(1n+n,Word.shr.pad(n,word)) == Word.shr.pad(n,P.overhang_bits(n,word)) : Word(1n+n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: {==}
        case WCon{True{},+tail}:
          Equal.cong(Word(1n+p),Word(2n+p),value => WCon{False{},value},
            P.overhang_bits(1n+p,Word.shr.pad(p,tail)),Word.shr.pad(p,P.overhang_bits(p,tail)),overhang_pad(p,tail))

def overhang_erase(+n: Nat, +word: Word(n), +row: Nat, full: {C.bit(n,word,row) == True{} : Bool}) ->
  {P.overhang_bits(n,C.erase(n,word,row)) == C.erase(n,P.overhang_bits(n,word),row) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word row:
        case WCon{False{},tail} 0n:
          Empty.absurd({P.overhang_bits(1n+p,Word.shr.pad(p,tail)) == Word.shr.pad(p,tail) : Word(1n+p)},A.false_true(full))
        case WCon{True{},tail} 0n: overhang_pad(p,tail)
        case WCon{False{},tail} 1n+r: {==}
        case WCon{True{},+tail} 1n+r:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            P.overhang_bits(p,C.erase(p,tail,r)),C.erase(p,P.overhang_bits(p,tail),r),overhang_erase(p,tail,r,full))

def overhang_erase_column(+column: U32, +row: Nat, full: {C.cell(column,row) == True{} : Bool}) ->
  {P.overhang_spec(C.erase_column(column,row)) == C.erase_column(P.overhang_spec(column),row) : U32}:
  match column:
    case U32{word}:
      Equal.cong(Word(32n),U32,value => U32{value},P.overhang_bits(32n,C.erase(32n,word,row)),
        C.erase(32n,P.overhang_bits(32n,word),row),overhang_erase(32n,word,row,full))

def overhang_full_row(+column: U32, +row: Nat, full: {C.cell(column,row) == True{} : Bool}) ->
  {P.overhang(G.collapse_col(column,U32.sub(U32.shln(1,row),1))) ==
    G.collapse_col(P.overhang(column),U32.sub(U32.shln(1,row),1)) : U32}:
  %Equal.sym(U32,G.collapse_col(column,U32.sub(U32.shln(1,row),1)),C.erase_column(column,row),Collapse.column_exact(column,row)) :
    {P.overhang(_) == G.collapse_col(P.overhang(column),U32.sub(U32.shln(1,row),1)) : U32}
  %Equal.sym(U32,G.collapse_col(P.overhang(column),U32.sub(U32.shln(1,row),1)),C.erase_column(P.overhang(column),row),Collapse.column_exact(P.overhang(column),row)) :
    {P.overhang(C.erase_column(column,row)) == _ : U32}
  %Equal.sym(U32,P.overhang(C.erase_column(column,row)),P.overhang_spec(C.erase_column(column,row)),overhang(C.erase_column(column,row))) :
    {_ == C.erase_column(P.overhang(column),row) : U32}
  %Equal.sym(U32,P.overhang(column),P.overhang_spec(column),overhang(column)) :
    {P.overhang_spec(C.erase_column(column,row)) == C.erase_column(_,row) : U32}
  overhang_erase_column(column,row,full)

def missing_bits(+n: Nat, mask: Word(n), word: Word(n)) -> Nat:
  C.count(n,Word.and(n,mask,Word.not(n,word)))

def missing_pad(+n: Nat, +mask: Word(n), +word: Word(n)) ->
  {missing_bits(1n+n,Word.shr.pad(n,mask),Word.shr.pad(n,word)) == missing_bits(n,mask,word) : Nat}:
  match n:
    case 0n:
      match mask word:
        case WNil{} WNil{}: {==}
    case 1n+p:
      match mask word:
        case WCon{False{},mt} WCon{head,tail}: missing_pad(p,mt,tail)
        case WCon{True{},mt} WCon{True{},tail}: missing_pad(p,mt,tail)
        case WCon{True{},+mt} WCon{False{},+tail}:
          Equal.cong(Nat,Nat,value => 1n+value,
            missing_bits(1n+p,Word.shr.pad(p,mt),Word.shr.pad(p,tail)),missing_bits(p,mt,tail),missing_pad(p,mt,tail))

def missing_erase(+n: Nat, +mask: Word(n), +word: Word(n), +row: Nat,
  full: {C.bit(n,word,row) == True{} : Bool}) ->
  {missing_bits(n,C.erase(n,mask,row),C.erase(n,word,row)) == missing_bits(n,mask,word) : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match mask word row:
        case WCon{mh,mt} WCon{False{},tail} 0n:
          Empty.absurd({missing_bits(1n+p,C.erase(1n+p,WCon{mh,mt},0n),C.erase(1n+p,WCon{False{},tail},0n)) ==
            missing_bits(1n+p,WCon{mh,mt},WCon{False{},tail}) : Nat},A.false_true(full))
        case WCon{mh,mt} WCon{True{},tail} 0n: missing_pad(p,mt,tail)
        case WCon{False{},mt} WCon{head,tail} 1n+r: missing_erase(p,mt,tail,r,full)
        case WCon{True{},mt} WCon{True{},tail} 1n+r: missing_erase(p,mt,tail,r,full)
        case WCon{True{},+mt} WCon{False{},+tail} 1n+r:
          Equal.cong(Nat,Nat,value => 1n+value,
            missing_bits(p,C.erase(p,mt,r),C.erase(p,tail,r)),missing_bits(p,mt,tail),missing_erase(p,mt,tail,r,full))

def missing_erase_column(+mask: U32, +column: U32, +row: Nat, full: {C.cell(column,row) == True{} : Bool}) ->
  {P.missing(C.erase_column(mask,row),C.erase_column(column,row)) == P.missing(mask,column) : Nat}:
  match mask column:
    case U32{mw} U32{cw}: missing_erase(32n,mw,cw,row,full)

def missing_full_row(+mask: U32, +column: U32, +row: Nat, full: {C.cell(column,row) == True{} : Bool}) ->
  {P.missing(G.collapse_col(mask,U32.sub(U32.shln(1,row),1)),G.collapse_col(column,U32.sub(U32.shln(1,row),1))) ==
    P.missing(mask,column) : Nat}:
  %Equal.sym(U32,G.collapse_col(mask,U32.sub(U32.shln(1,row),1)),C.erase_column(mask,row),Collapse.column_exact(mask,row)) :
    {P.missing(_,G.collapse_col(column,U32.sub(U32.shln(1,row),1))) == P.missing(mask,column) : Nat}
  %Equal.sym(U32,G.collapse_col(column,U32.sub(U32.shln(1,row),1)),C.erase_column(column,row),Collapse.column_exact(column,row)) :
    {P.missing(C.erase_column(mask,row),_) == P.missing(mask,column) : Nat}
  missing_erase_column(mask,column,row,full)

def erase_or(+n: Nat, +left: Word(n), +right: Word(n), +row: Nat) ->
  {C.erase(n,Word.or(n,left,right),row) == Word.or(n,C.erase(n,left,row),C.erase(n,right,row)) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match left right row:
        case WCon{lh,lt} WCon{rh,rt} 0n: Bits.pad_or(p,lt,rt)
        case WCon{lh,+lt} WCon{rh,+rt} 1n+r:
          Equal.cong(Word(p),Word(1n+p),value => WCon{Bool.or(lh,rh),value},
            C.erase(p,Word.or(p,lt,rt),r),Word.or(p,C.erase(p,lt,r),C.erase(p,rt,r)),erase_or(p,lt,rt,r))

def erase_column_or(+left: U32, +right: U32, +row: Nat) ->
  {C.erase_column(U32.or(left,right),row) == U32.or(C.erase_column(left,row),C.erase_column(right,row)) : U32}:
  match left right:
    case U32{lw} U32{rw}:
      Equal.cong(Word(32n),U32,value => U32{value},C.erase(32n,Word.or(32n,lw,rw),row),
        Word.or(32n,C.erase(32n,lw,row),C.erase(32n,rw,row)),erase_or(32n,lw,rw,row))

def collapse_or(+left: U32, +right: U32, +row: Nat) ->
  {G.collapse_col(U32.or(left,right),U32.sub(U32.shln(1,row),1)) ==
    U32.or(G.collapse_col(left,U32.sub(U32.shln(1,row),1)),G.collapse_col(right,U32.sub(U32.shln(1,row),1))) : U32}:
  %Equal.sym(U32,G.collapse_col(U32.or(left,right),U32.sub(U32.shln(1,row),1)),C.erase_column(U32.or(left,right),row),Collapse.column_exact(U32.or(left,right),row)) :
    {_ == U32.or(G.collapse_col(left,U32.sub(U32.shln(1,row),1)),G.collapse_col(right,U32.sub(U32.shln(1,row),1))) : U32}
  %Equal.sym(U32,G.collapse_col(left,U32.sub(U32.shln(1,row),1)),C.erase_column(left,row),Collapse.column_exact(left,row)) :
    {C.erase_column(U32.or(left,right),row) == U32.or(_,G.collapse_col(right,U32.sub(U32.shln(1,row),1))) : U32}
  %Equal.sym(U32,G.collapse_col(right,U32.sub(U32.shln(1,row),1)),C.erase_column(right,row),Collapse.column_exact(right,row)) :
    {C.erase_column(U32.or(left,right),row) == U32.or(C.erase_column(left,row),_) : U32}
  erase_column_or(left,right,row)

def collapse_zero(+keep: U32) -> {G.collapse_col(0,keep) == 0 : U32}:
  %Equal.sym(U32,U32.and(0,keep),0,Algebra.u32_and_zero(keep)) :
    {U32.or(_,U32.and(0,U32.not(keep))) == 0 : U32}
  %Equal.sym(U32,U32.and(0,U32.not(keep)),0,Algebra.u32_and_zero(U32.not(keep))) :
    {U32.or(0,_) == 0 : U32}
  {==}

def FullColumns(columns: +List<U32>, +row: Nat) -> Data:
  match columns:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,{C.cell(head,row) == True{} : Bool},_ => FullColumns(tail,row)>

def marked_full_row(+columns: +List<U32>, +row: Nat, full: FullColumns(columns,row)) ->
  {P.marked(Mask.collapse_columns(columns,row)) == G.collapse_col(P.marked(columns),U32.sub(U32.shln(1,row),1)) : U32}:
  match columns full:
    case Nil{} Unit{}:
      Equal.sym(U32,G.collapse_col(0,U32.sub(U32.shln(1,row),1)),0,collapse_zero(U32.sub(U32.shln(1,row),1)))
    case Con{+head,+tail} Tuple{first,rest}:
      %Equal.sym(U32,P.overhang(G.collapse_col(head,U32.sub(U32.shln(1,row),1))),
        G.collapse_col(P.overhang(head),U32.sub(U32.shln(1,row),1)),overhang_full_row(head,row,first)) :
        {U32.or(_,P.marked(Mask.collapse_columns(tail,row))) == G.collapse_col(P.marked(Con{head,tail}),U32.sub(U32.shln(1,row),1)) : U32}
      %Equal.sym(U32,P.marked(Mask.collapse_columns(tail,row)),G.collapse_col(P.marked(tail),U32.sub(U32.shln(1,row),1)),marked_full_row(tail,row,rest)) :
        {U32.or(G.collapse_col(P.overhang(head),U32.sub(U32.shln(1,row),1)),_) == G.collapse_col(P.marked(Con{head,tail}),U32.sub(U32.shln(1,row),1)) : U32}
      Equal.sym(U32,G.collapse_col(U32.or(P.overhang(head),P.marked(tail)),U32.sub(U32.shln(1,row),1)),
        U32.or(G.collapse_col(P.overhang(head),U32.sub(U32.shln(1,row),1)),G.collapse_col(P.marked(tail),U32.sub(U32.shln(1,row),1))),
        collapse_or(P.overhang(head),P.marked(tail),row))

def cost_full_row(+columns: +List<U32>, +mask: U32, +row: Nat, full: FullColumns(columns,row)) ->
  {P.cost(Mask.collapse_columns(columns,row),G.collapse_col(mask,U32.sub(U32.shln(1,row),1))) == P.cost(columns,mask) : Nat}:
  match columns full:
    case Nil{} Unit{}: {==}
    case Con{+head,+tail} Tuple{first,rest}:
      %Equal.sym(Nat,P.missing(G.collapse_col(mask,U32.sub(U32.shln(1,row),1)),G.collapse_col(head,U32.sub(U32.shln(1,row),1))),
        P.missing(mask,head),missing_full_row(mask,head,row,first)) :
        {Nat.add(_,P.cost(Mask.collapse_columns(tail,row),G.collapse_col(mask,U32.sub(U32.shln(1,row),1)))) == P.cost(Con{head,tail},mask) : Nat}
      Equal.cong(Nat,Nat,value => Nat.add(P.missing(mask,head),value),
        P.cost(Mask.collapse_columns(tail,row),G.collapse_col(mask,U32.sub(U32.shln(1,row),1))),P.cost(tail,mask),cost_full_row(tail,mask,row,rest))

def columns_collapse(+board: G.Board, +row: Nat) ->
  {P.columns(G.collapse(board,U32.sub(U32.shln(1,row),1))) == Mask.collapse_columns(P.columns(board),row) : +List<U32>}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def full_from_bits(+board: G.Board, +row: Nat, full: Count.FullBits(board,row)) -> FullColumns(P.columns(board),row):
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}:
      match full:
        case (ha,hb,hc,hd,he,hf,hg,hh,hi,hj): (ha,(hb,(hc,(hd,(he,(hf,(hg,(hh,(hi,(hj,Unit{}))))))))))

def full_columns(+board: G.Board, +row: Nat, full: {C.full_at(board,row) == True{} : Bool}) -> FullColumns(P.columns(board),row):
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      full_from_bits(G.Board{a,b,c,d,e,f,g,h,i,j},row,
        Count.all_true(C.cell(a,row),C.cell(b,row),C.cell(c,row),C.cell(d,row),C.cell(e,row),C.cell(f,row),C.cell(g,row),C.cell(h,row),C.cell(i,row),C.cell(j,row),full))

def full_row(+board: G.Board, +row: Nat, full: {C.full_at(board,row) == True{} : Bool}) ->
  {P.value(G.collapse(board,U32.sub(U32.shln(1,row),1))) == P.value(board) : Nat}:
  +bits = full_columns(board,row,full)
  %Equal.sym(+List<U32>,P.columns(G.collapse(board,U32.sub(U32.shln(1,row),1))),Mask.collapse_columns(P.columns(board),row),columns_collapse(board,row)) :
    {P.cost(_,P.marked(_)) == P.value(board) : Nat}
  %Equal.sym(U32,P.marked(Mask.collapse_columns(P.columns(board),row)),G.collapse_col(P.marked(P.columns(board)),U32.sub(U32.shln(1,row),1)),marked_full_row(P.columns(board),row,bits)) :
    {P.cost(Mask.collapse_columns(P.columns(board),row),_) == P.value(board) : Nat}
  cost_full_row(P.columns(board),P.marked(P.columns(board)),row,bits)

def clear(+fuel: Nat, +mask: U32, +board: G.Board, +count: Nat, +done: Bool,
  +sync: {G.full_rows(board) == mask : U32}, aligned: {U32.is_zero(mask) == done : Bool}) ->
  {P.cleared_value(G.clear(fuel,mask,board,count,done)) == P.value(board) : Nat}:
  match fuel done:
    case 0n _: {==}
    case 1n+p True{}: {==}
    case 1n+p False{}:
      +keep = U32.sub(U32.shln(1,U32.ctz(mask)),1)
      +next = G.collapse_col(mask,keep)
      Equal.trans(Nat,P.cleared_value(G.clear(p,next,G.collapse(board,keep),1n+count,U32.is_zero(next))),
        P.value(G.collapse(board,keep)),P.value(board),
        clear(p,next,G.collapse(board,keep),1n+count,U32.is_zero(next),FullClear.next_sync(board,mask,sync),{==}),
        full_row(board,U32.ctz(mask),FullClear.chosen_full(board,mask,aligned,sync)))

def clearing(+fuel: Nat, +board: G.Board, +count: Nat) ->
  {P.cleared_value(G.clear(fuel,G.full_rows(board),board,count,U32.is_zero(G.full_rows(board)))) == P.value(board) : Nat}:
  clear(fuel,G.full_rows(board),board,count,U32.is_zero(G.full_rows(board)),{==},{==})

def solid_list(columns: +List<U32>) -> Bool:
  match columns:
    case Nil{}: True{}
    case Con{head,Nil{}}: U32.is_zero(P.overhang(head))
    case Con{head,Con{next,tail}}:
      Bool.and(U32.is_zero(P.overhang(head)),solid_list(Con{next,tail}))

def marked_solid(+columns: +List<U32>, +solid: {solid_list(columns) == True{} : Bool}) ->
  {P.marked(columns) == 0 : U32}:
  match columns:
    case Nil{}: {==}
    case Con{+head,Nil{}}:
      %Equal.sym(U32,P.overhang(head),0,FullClear.zero_true(P.overhang(head),solid)) :
        {U32.or(_,0) == 0 : U32}
      {==}
    case Con{+head,Con{+next,+tail}}:
      %Equal.sym(U32,P.overhang(head),0,
        FullClear.zero_true(P.overhang(head),Equality.and_left(U32.is_zero(P.overhang(head)),solid_list(Con{next,tail}),solid))) :
        {U32.or(_,P.marked(Con{next,tail})) == 0 : U32}
      %Equal.sym(U32,P.marked(Con{next,tail}),0,
        marked_solid(Con{next,tail},Equality.and_right(U32.is_zero(P.overhang(head)),solid_list(Con{next,tail}),solid))) :
        {U32.or(0,_) == 0 : U32}
      {==}

def solid_flags(+board: G.Board, solid: {SolidSpec.columns(board) == True{} : Bool}) ->
  {solid_list(P.columns(board)) == True{} : Bool}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: solid

def missing_zero(+column: U32) -> {P.missing(0,column) == 0n : Nat}:
  %Equal.sym(U32,U32.and(0,U32.not(column)),0,Algebra.u32_and_zero(U32.not(column))) :
    {C.column_count(_) == 0n : Nat}
  {==}

def cost_zero(+columns: +List<U32>) -> {P.cost(columns,0) == 0n : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      %Equal.sym(Nat,P.missing(0,head),0n,missing_zero(head)) :
        {Nat.add(_,P.cost(tail,0)) == 0n : Nat}
      cost_zero(tail)

def solid_zero(+board: G.Board, solid: {SolidSpec.columns(board) == True{} : Bool}) -> {P.value(board) == 0n : Nat}:
  %Equal.sym(U32,P.marked(P.columns(board)),0,marked_solid(P.columns(board),solid_flags(board,solid))) :
    {P.cost(P.columns(board),_) == 0n : Nat}
  cost_zero(P.columns(board))

def spec_list(columns: +List<U32>) -> U32:
  match columns:
    case Nil{}: 0
    case Con{head,tail}: U32.or(P.overhang_spec(head),spec_list(tail))

def marked_exact(+columns: +List<U32>) -> {P.marked(columns) == spec_list(columns) : U32}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      %Equal.sym(U32,P.overhang(head),P.overhang_spec(head),overhang(head)) :
        {U32.or(_,P.marked(tail)) == spec_list(Con{head,tail}) : U32}
      Equal.cong(U32,U32,value => U32.or(P.overhang_spec(head),value),P.marked(tail),spec_list(tail),marked_exact(tail))

def required_exact(+board: G.Board) -> {P.marked(P.columns(board)) == P.required_spec(board) : U32}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: marked_exact([a,b,c,d,e,f,g,h,i,j])

def deficits_cost(+board: G.Board, +mask: U32) ->
  {P.cost(P.columns(board),mask) == C.total(P.deficits(mask,board)) : Nat}:
  match board:
    case G.Board{a,b,c,d,e,f,g,h,i,j}: {==}

def exact(+board: G.Board) -> {P.value(board) == P.value_spec(board) : Nat}:
  %Equal.sym(U32,P.marked(P.columns(board)),P.required_spec(board),required_exact(board)) :
    {P.cost(P.columns(board),_) == P.value_spec(board) : Nat}
  deficits_cost(board,P.required_spec(board))
