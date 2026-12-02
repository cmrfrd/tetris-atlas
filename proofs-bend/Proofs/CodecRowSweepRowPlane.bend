import Base
import ../Tetris/CodecPrefix.bend as Prefix
import ../Tetris/Solid.bend as Solid
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepRowGate.bend as Gate
import ./CodecRowSweepRowMasks.bend as DecoderProof
import ./CodecRowSweepRowPlaneLaws.bend as Laws
import ./Reflection.bend as Reflect

def or_right_false(a: Bool) -> {Bool.or(a,False{}) == a : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def or_cross(a: Bool,b: Bool,c: Bool,d: Bool) ->
  {Bool.or(Bool.or(a,b),Bool.or(c,d)) == Bool.or(Bool.or(a,c),Bool.or(b,d)) : Bool}:
  match a b c:
    case True{} _ _: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

def or_cong(+a: Bool,+b: Bool,+x: Bool,+y: Bool,first: {a == x : Bool},second: {b == y : Bool}) ->
  {Bool.or(a,b) == Bool.or(x,y) : Bool}:
  Equal.trans(Bool,Bool.or(a,b),Bool.or(x,b),Bool.or(x,y),
    Equal.cong(Bool,Bool,k => Bool.or(k,b),a,x,first),Equal.cong(Bool,Bool,Bool.or(x),b,y,second))

def row_occupied(at: Bool,+n: Nat,+above: Word(n)) ->
  {Bool.not(Solid.zero_bits(1n+n,WCon{at,above})) ==
    Bool.or(at,Bool.not(Solid.zero_bits(n,above))) : Bool}:
  match at:
    case False{}: {==}
    case True{}: {==}

def occupied_lower(+n: Nat,+width: Nat,+row: Word(width),+above: Grid.Grid(n,width)) ->
  {Laws.occupied(1n+n,width,Grid.Line{row,above}) ==
    Bool.or(Masks.reduce(False{},width,row),Laws.occupied(n,width,above)) : Bool}:
  row_occupied(Masks.reduce(False{},width,row),n,Masks.rows_mask(False{},n,width,above))

def empty_reduce(width: Nat) -> {Masks.reduce(False{},width,Word.zero(width)) == False{} : Bool}:
  match width:
    case 0n: {==}
    case 1n++n:
      +tail = Masks.reduce(False{},n,Word.zero(n))
      Equal.trans(Bool,Bool.or(tail,False{}),tail,False{},or_right_false(tail),empty_reduce(n))

def union_reduce(width: Nat,a: Word(width),b: Word(width)) ->
  {Masks.reduce(False{},width,Word.or(width,a,b)) ==
    Bool.or(Masks.reduce(False{},width,a),Masks.reduce(False{},width,b)) : Bool}:
  match width a b:
    case 0n WNil{} WNil{}: {==}
    case 1n++k WCon{+x,+xs} WCon{+y,+ys}:
      +first = Masks.reduce(False{},k,xs)
      +second = Masks.reduce(False{},k,ys)
      +union = Masks.reduce(False{},k,Word.or(k,xs,ys))
      +bits = Bool.or(x,y)
      Equal.trans(Bool,Bool.or(union,bits),Bool.or(Bool.or(first,second),bits),
        Bool.or(Bool.or(first,x),Bool.or(second,y)),
        Equal.cong(Bool,Bool,k => Bool.or(k,bits),union,Bool.or(first,second),union_reduce(k,xs,ys)),
        or_cross(first,second,x,y))

def Laws.codec_row_sweep_mask_at_row(all,below,higher,width,bottom,row,above):
  match below bottom:
    case 0n Unit{}: {==}
    case 1n+k Grid.Line{_,rest}:
      Laws.codec_row_sweep_mask_at_row(all,k,higher,width,rest,row,above)

def Laws.codec_row_sweep_mask_above_row(below,higher,width,bottom,row,above):
  match below bottom:
    case 0n Unit{}: {==}
    case 1n+k Grid.Line{_,rest}:
      Laws.codec_row_sweep_mask_above_row(k,higher,width,rest,row,above)

def Laws.codec_row_sweep_split_occupancy(height,left,right,done,pending):
  match height done pending:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+row,+above} Grid.Line{+other,+rest}:
      +width = Nat.add(left,right)
      +joined = Laws.join_rows(k,left,right,above,rest)
      +front = Prefix.join(left,right,row,other)
      +all = Laws.occupied(1n+k,width,Grid.Line{front,joined})
      +cells = Masks.reduce(False{},width,front)
      +prior = Laws.occupied(k,width,joined)
      +a = Masks.reduce(False{},left,row)
      +b = Masks.reduce(False{},right,other)
      +c = Laws.occupied(k,left,above)
      +d = Laws.occupied(k,right,rest)
      +lhs = Laws.occupied(1n+k,left,Grid.Line{row,above})
      +rhs = Laws.occupied(1n+k,right,Grid.Line{other,rest})
      Equal.trans(Bool,all,Bool.or(cells,prior),Bool.or(lhs,rhs),occupied_lower(k,width,front,joined),
        Equal.trans(Bool,Bool.or(cells,prior),Bool.or(Bool.or(a,b),Bool.or(c,d)),Bool.or(lhs,rhs),
          or_cong(cells,prior,Bool.or(a,b),Bool.or(c,d),Gate.reduce_join(False{},left,right,row,other),
            Laws.codec_row_sweep_split_occupancy(k,left,right,above,rest)),
          Equal.trans(Bool,Bool.or(Bool.or(a,b),Bool.or(c,d)),Bool.or(Bool.or(a,c),Bool.or(b,d)),Bool.or(lhs,rhs),
            or_cross(a,b,c,d),or_cong(Bool.or(a,c),Bool.or(b,d),lhs,rhs,
              Equal.sym(Bool,lhs,Bool.or(a,c),occupied_lower(k,left,row,above)),
              Equal.sym(Bool,rhs,Bool.or(b,d),occupied_lower(k,right,other,rest))))))

def Laws.codec_row_sweep_union_occupancy(height,width,rows):
  match height rows:
    case 0n Unit{}: empty_reduce(width)
    case 1n++k Grid.Line{+row,+above}:
      +union = Grid.row_union(width,Grid.row_words(k,width,above))
      +before = Masks.reduce(False{},width,union)
      +here = Masks.reduce(False{},width,row)
      +previous = Laws.occupied(k,width,above)
      +all = Laws.occupied(1n+k,width,Grid.Line{row,above})
      Equal.trans(Bool,Masks.reduce(False{},width,Word.or(width,union,row)),Bool.or(before,here),all,
        union_reduce(width,union,row),
        Equal.trans(Bool,Bool.or(before,here),Bool.or(here,previous),all,
          Equal.trans(Bool,Bool.or(before,here),Bool.or(here,before),Bool.or(here,previous),
            Reflect.or_comm(before,here),
            Equal.cong(Bool,Bool,Bool.or(here),before,previous,Laws.codec_row_sweep_union_occupancy(k,width,above))),
          Equal.sym(Bool,all,Bool.or(here,previous),occupied_lower(k,width,row,above))))
