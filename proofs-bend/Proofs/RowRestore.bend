import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Occupancy.bend as O
import ../Rules/RowRestore.bend as R
import ../Rules/Clearing.bend as ClearingSpec
import ./Subset.bend as Subset
import ./Arithmetic.bend as A
import ./FullClear.bend as FullClear
import ./Solid.bend as Solid

# Trimming the high zero appended by filtering leaves every low bit intact.
def trim_pad(+n: Nat, +word: Word(n)) ->
  {R.trim(n,Word.shr.pad(n,word)) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{head,tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{head,value},
            R.trim(p,Word.shr.pad(p,tail)),tail,trim_pad(p,tail))

def word(+n: Nat, +original: Word(n), +removed: Word(n),
  covered: {Word.and(n,original,removed) == removed : Word(n)}) ->
  {R.restore(n,removed,C.filter(n,original,removed)) == original : Word(n)}:
  match n:
    case 0n:
      match original:
        case WNil{}: {==}
    case 1n+p:
      match original removed:
        case WCon{head,tail} WCon{False{},rest}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{head,value},
            R.restore(p,rest,C.filter(p,tail,rest)),tail,
            word(p,tail,rest,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{head,tail},WCon{False{},rest}),WCon{False{},rest},covered)))
        case WCon{True{},tail} WCon{True{},rest}:
          %Equal.sym(Word(p),R.trim(p,Word.shr.pad(p,C.filter(p,tail,rest))),C.filter(p,tail,rest),trim_pad(p,C.filter(p,tail,rest))) :
            {WCon{True{},R.restore(p,rest,_)} == WCon{True{},tail} : Word(1n+p)}
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},
            R.restore(p,rest,C.filter(p,tail,rest)),tail,
            word(p,tail,rest,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,WCon{True{},tail},WCon{True{},rest}),WCon{True{},rest},covered)))
        case WCon{False{},tail} WCon{True{},rest}:
          Empty.absurd({R.restore(1n+p,WCon{True{},rest},C.filter(1n+p,WCon{False{},tail},WCon{True{},rest})) == WCon{False{},tail} : Word(1n+p)},
            A.false_true(Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,WCon{False{},tail},WCon{True{},rest}),WCon{True{},rest},covered)))

def column(+original: U32, +removed: U32,
  covered: {U32.and(original,removed) == removed : U32}) ->
  {R.column(C.filter_column(original,removed),removed) == original : U32}:
  match original removed:
    case U32{a} U32{b}:
      Equal.cong(Word(32n),U32,value => U32{value},R.restore(32n,b,C.filter(32n,a,b)),a,
        word(32n,a,b,Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{a},U32{b}),U32{b},covered)))

# Lift both tail inclusions, keeping computed pairs as helper parameters.
def cons_parts(+n: Nat, +ah: Bool, +bh: Bool, +mh: Bool,
  +at: Word(n), +bt: Word(n), +mt: Word(n),
  left_head: {Bool.and(ah,mh) == mh : Bool},
  right_head: {Bool.and(bh,mh) == mh : Bool},
  tails: {Word.and(n,at,mt) == mt : Word(n)} & {Word.and(n,bt,mt) == mt : Word(n)}) ->
  {Word.and(1n+n,WCon{ah,at},WCon{mh,mt}) == WCon{mh,mt} : Word(1n+n)} &
  {Word.and(1n+n,WCon{bh,bt},WCon{mh,mt}) == WCon{mh,mt} : Word(1n+n)}:
  (left,right) = tails
  (Equal.trans(Word(1n+n),WCon{Bool.and(ah,mh),Word.and(n,at,mt)},WCon{Bool.and(ah,mh),mt},WCon{mh,mt},
    Equal.cong(Word(n),Word(1n+n),value => WCon{Bool.and(ah,mh),value},Word.and(n,at,mt),mt,left),
    Equal.cong(Bool,Word(1n+n),value => WCon{value,mt},Bool.and(ah,mh),mh,left_head)),
   Equal.trans(Word(1n+n),WCon{Bool.and(bh,mh),Word.and(n,bt,mt)},WCon{Bool.and(bh,mh),mt},WCon{mh,mt},
    Equal.cong(Word(n),Word(1n+n),value => WCon{Bool.and(bh,mh),value},Word.and(n,bt,mt),mt,right),
    Equal.cong(Bool,Word(1n+n),value => WCon{value,mt},Bool.and(bh,mh),mh,right_head)))

# A selected bit of an intersection is selected in both operands.
def word_parts(+n: Nat, +a: Word(n), +b: Word(n), +mask: Word(n),
  covered: {Word.and(n,Word.and(n,a,b),mask) == mask : Word(n)}) ->
  {Word.and(n,a,mask) == mask : Word(n)} & {Word.and(n,b,mask) == mask : Word(n)}:
  match n:
    case 0n:
      match mask:
        case WNil{}: ({==},{==})
    case 1n+p:
      match a b mask:
        case WCon{False{},+at} WCon{False{},+bt} WCon{False{},+mt}:
          cons_parts(p,False{},False{},False{},at,bt,mt,{==},{==},
            word_parts(p,at,bt,mt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,Word.and(1n+p,WCon{False{},at},WCon{False{},bt}),WCon{False{},mt}),WCon{False{},mt},covered)))
        case WCon{False{},+at} WCon{False{},+bt} WCon{True{},+mt}:
          Empty.absurd({Word.and(1n+p,WCon{False{},at},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)} & {Word.and(1n+p,WCon{False{},bt},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)},
            A.false_true(Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,Word.and(1n+p,WCon{False{},at},WCon{False{},bt}),WCon{True{},mt}),WCon{True{},mt},covered)))
        case WCon{False{},+at} WCon{True{},+bt} WCon{False{},+mt}:
          cons_parts(p,False{},True{},False{},at,bt,mt,{==},{==},
            word_parts(p,at,bt,mt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,Word.and(1n+p,WCon{False{},at},WCon{True{},bt}),WCon{False{},mt}),WCon{False{},mt},covered)))
        case WCon{False{},+at} WCon{True{},+bt} WCon{True{},+mt}:
          Empty.absurd({Word.and(1n+p,WCon{False{},at},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)} & {Word.and(1n+p,WCon{True{},bt},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)},
            A.false_true(Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,Word.and(1n+p,WCon{False{},at},WCon{True{},bt}),WCon{True{},mt}),WCon{True{},mt},covered)))
        case WCon{True{},+at} WCon{False{},+bt} WCon{False{},+mt}:
          cons_parts(p,True{},False{},False{},at,bt,mt,{==},{==},
            word_parts(p,at,bt,mt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,Word.and(1n+p,WCon{True{},at},WCon{False{},bt}),WCon{False{},mt}),WCon{False{},mt},covered)))
        case WCon{True{},+at} WCon{False{},+bt} WCon{True{},+mt}:
          Empty.absurd({Word.and(1n+p,WCon{True{},at},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)} & {Word.and(1n+p,WCon{False{},bt},WCon{True{},mt}) == WCon{True{},mt} : Word(1n+p)},
            A.false_true(Equal.cong(Word(1n+p),Bool,value => C.bit(1n+p,value,0n),
              Word.and(1n+p,Word.and(1n+p,WCon{True{},at},WCon{False{},bt}),WCon{True{},mt}),WCon{True{},mt},covered)))
        case WCon{True{},+at} WCon{True{},+bt} WCon{False{},+mt}:
          cons_parts(p,True{},True{},False{},at,bt,mt,{==},{==},
            word_parts(p,at,bt,mt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,Word.and(1n+p,WCon{True{},at},WCon{True{},bt}),WCon{False{},mt}),WCon{False{},mt},covered)))
        case WCon{True{},+at} WCon{True{},+bt} WCon{True{},+mt}:
          cons_parts(p,True{},True{},True{},at,bt,mt,{==},{==},
            word_parts(p,at,bt,mt,Equal.cong(Word(1n+p),Word(p),value => Subset.tail(p,value),
              Word.and(1n+p,Word.and(1n+p,WCon{True{},at},WCon{True{},bt}),WCon{True{},mt}),WCon{True{},mt},covered)))

def u32_parts(+aw: Word(32n), +bw: Word(32n), +mw: Word(32n),
  tails: {Word.and(32n,aw,mw) == mw : Word(32n)} & {Word.and(32n,bw,mw) == mw : Word(32n)}) ->
  {U32.and(U32{aw},U32{mw}) == U32{mw} : U32} & {U32.and(U32{bw},U32{mw}) == U32{mw} : U32}:
  (left,right) = tails
  (Equal.cong(Word(32n),U32,value => U32{value},Word.and(32n,aw,mw),mw,left),
   Equal.cong(Word(32n),U32,value => U32{value},Word.and(32n,bw,mw),mw,right))

def parts(+a: U32, +b: U32, +mask: U32,
  covered: {U32.and(U32.and(a,b),mask) == mask : U32}) ->
  {U32.and(a,mask) == mask : U32} & {U32.and(b,mask) == mask : U32}:
  match a b mask:
    case U32{aw} U32{bw} U32{mw}:
      u32_parts(aw,bw,mw,word_parts(32n,aw,bw,mw,Equal.cong(U32,Word(32n),value => Subset.bits(value),
        U32.and(U32.and(U32{aw},U32{bw}),U32{mw}),U32{mw},covered)))

def part_left(+a: U32, +b: U32, +mask: U32,
  covered: {U32.and(U32.and(a,b),mask) == mask : U32}) -> {U32.and(a,mask) == mask : U32}:
  Pair.fst({U32.and(a,mask) == mask : U32},{U32.and(b,mask) == mask : U32},parts(a,b,mask,covered))

def part_right(+a: U32, +b: U32, +mask: U32,
  covered: {U32.and(U32.and(a,b),mask) == mask : U32}) -> {U32.and(b,mask) == mask : U32}:
  Pair.snd({U32.and(a,mask) == mask : U32},{U32.and(b,mask) == mask : U32},parts(a,b,mask,covered))

def board(+original: G.Board, +removed: U32,
  +covered: {U32.and(G.full_rows(original),removed) == removed : U32}) ->
  {R.board(C.filter_board(original,removed),removed) == original : G.Board}:
  match original:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      +p9 = part_left(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h),i),j,removed,covered)
      +cj = part_right(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h),i),j,removed,covered)
      +p8 = part_left(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h),i,removed,p9)
      +ci = part_right(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h),i,removed,p9)
      +p7 = part_left(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h,removed,p8)
      +ch = part_right(U32.and(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g),h,removed,p8)
      +p6 = part_left(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g,removed,p7)
      +cg = part_right(U32.and(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f),g,removed,p7)
      +p5 = part_left(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f,removed,p6)
      +cf = part_right(U32.and(U32.and(U32.and(U32.and(a,b),c),d),e),f,removed,p6)
      +p4 = part_left(U32.and(U32.and(U32.and(a,b),c),d),e,removed,p5)
      +ce = part_right(U32.and(U32.and(U32.and(a,b),c),d),e,removed,p5)
      +p3 = part_left(U32.and(U32.and(a,b),c),d,removed,p4)
      +cd = part_right(U32.and(U32.and(a,b),c),d,removed,p4)
      +p2 = part_left(U32.and(a,b),c,removed,p3)
      +cc = part_right(U32.and(a,b),c,removed,p3)
      +ca = part_left(a,b,removed,p2)
      +cb = part_right(a,b,removed,p2)
      %Equal.sym(U32,R.column(C.filter_column(a,removed),removed),a,column(a,removed,ca)) :
        {G.Board{_,R.column(C.filter_column(b,removed),removed),R.column(C.filter_column(c,removed),removed),R.column(C.filter_column(d,removed),removed),R.column(C.filter_column(e,removed),removed),R.column(C.filter_column(f,removed),removed),R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(b,removed),removed),b,column(b,removed,cb)) :
        {G.Board{a,_,R.column(C.filter_column(c,removed),removed),R.column(C.filter_column(d,removed),removed),R.column(C.filter_column(e,removed),removed),R.column(C.filter_column(f,removed),removed),R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(c,removed),removed),c,column(c,removed,cc)) :
        {G.Board{a,b,_,R.column(C.filter_column(d,removed),removed),R.column(C.filter_column(e,removed),removed),R.column(C.filter_column(f,removed),removed),R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(d,removed),removed),d,column(d,removed,cd)) :
        {G.Board{a,b,c,_,R.column(C.filter_column(e,removed),removed),R.column(C.filter_column(f,removed),removed),R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(e,removed),removed),e,column(e,removed,ce)) :
        {G.Board{a,b,c,d,_,R.column(C.filter_column(f,removed),removed),R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(f,removed),removed),f,column(f,removed,cf)) :
        {G.Board{a,b,c,d,e,_,R.column(C.filter_column(g,removed),removed),R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(g,removed),removed),g,column(g,removed,cg)) :
        {G.Board{a,b,c,d,e,f,_,R.column(C.filter_column(h,removed),removed),R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(h,removed),removed),h,column(h,removed,ch)) :
        {G.Board{a,b,c,d,e,f,g,_,R.column(C.filter_column(i,removed),removed),R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(i,removed),removed),i,column(i,removed,ci)) :
        {G.Board{a,b,c,d,e,f,g,h,_,R.column(C.filter_column(j,removed),removed)} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      %Equal.sym(U32,R.column(C.filter_column(j,removed),removed),j,column(j,removed,cj)) :
        {G.Board{a,b,c,d,e,f,g,h,i,_} == G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      {==}

def self(+column: U32) -> {U32.and(column,column) == column : U32}:
  match column:
    case U32{bits}:
      Equal.cong(Word(32n),U32,value => U32{value},Word.and(32n,bits,bits),bits,Solid.and_self(32n,bits))

def clear_lift(+original: G.Board, cleared: G.Board & Nat,
  exact: ClearingSpec.Complete(original,G.full_rows(original),0n,cleared)) ->
  {R.board(O.result(cleared),G.full_rows(original)) == original : G.Board}:
  match cleared:
    case (+child,count):
      match exact:
        case (normal,filtered,counted,cells):
          Equal.trans(G.Board,R.board(child,G.full_rows(original)),R.board(C.filter_board(original,G.full_rows(original)),G.full_rows(original)),original,
            Equal.cong(G.Board,G.Board,value => R.board(value,G.full_rows(original)),child,C.filter_board(original,G.full_rows(original)),filtered),
            board(original,G.full_rows(original),self(G.full_rows(original))))

def actual_clear(+fuel: Nat, +original: G.Board,
  enough: {Nat.is_le(C.column_count(G.full_rows(original)),fuel) == True{} : Bool}) ->
  {R.board(O.result(G.clear(fuel,G.full_rows(original),original,0n,U32.is_zero(G.full_rows(original)))),G.full_rows(original)) == original : G.Board}:
  clear_lift(original,G.clear(fuel,G.full_rows(original),original,0n,U32.is_zero(G.full_rows(original))),FullClear.exact(fuel,original,enough))
