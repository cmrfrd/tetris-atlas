import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CapPersistence.bend as Order
import ./CodecRoofProfileLaws.bend as Laws
import ./FilterIndex.bend as Index
import ./Height.bend as Height
import ./Predecessor.bend as NatOrder
import ./Rows.bend as Rows
import ./Scan.bend as Scan
import ./WordEquality.bend as WordEq

type Compared<-n: Nat, -left: Word(n), -right: Word(n)> is Data:
  Same{equal: {left == right : Word(n)}}
  Different{row: Nat, bits: {Cells.bit(n, left, row) == Bool.not(Cells.bit(n, right, row)) : Bool}}

def lift_compare(+n: Nat, +head: Bool, +a: Word(n), +b: Word(n), compared: Compared<n, a, b>) ->
  Compared<1n+n, WCon{head, a}, WCon{head, b}>:
  match compared:
    case Same{equal}: Same{WordEq.cons(n, head, a, b, equal)}
    case Different{row, bits}: Different{1n+row, bits}

def compare_words(+n: Nat, +a: Word(n), +b: Word(n)) -> Compared<n, a, b>:
  match n a b:
    case 0n WNil{} WNil{}: Same{{==}}
    case 1n+k WCon{False{}, +left} WCon{False{}, +right}:
      lift_compare(k, False{}, left, right, compare_words(k, left, right))
    case 1n+k WCon{True{}, +left} WCon{True{}, +right}:
      lift_compare(k, True{}, left, right, compare_words(k, left, right))
    case 1n+k WCon{False{}, left} WCon{True{}, right}: Different{0n, {==}}
    case 1n+k WCon{True{}, left} WCon{False{}, right}: Different{0n, {==}}

def no_flip(+flag: Bool, not_same: {flag == Bool.not(flag) : Bool}) -> Empty:
  match flag:
    case True{}: A.false_true(Equal.sym(Bool, True{}, False{}, not_same))
    case False{}: A.false_true(not_same)

def equal_from(+n: Nat, +a: Word(n), +b: Word(n), compared: Compared<n, a, b>,
  bits: @+row: Nat -> {Cells.bit(n, a, row) == Cells.bit(n, b, row) : Bool}) ->
  {a == b : Word(n)}:
  match compared:
    case Same{equal}: equal
    case Different{+row, inverted}:
      +left = Cells.bit(n, a, row)
      +right = Cells.bit(n, b, row)
      Empty.absurd({a == b : Word(n)}, no_flip(right,
        Equal.trans(Bool, right, left, Bool.not(right), Equal.sym(Bool, left, right, bits(row)), inverted)))

def same_cell(+left: U32, +right: U32, +cut: Nat, +row: Nat,
  upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}) ->
  {Cells.cell(left, Nat.add(row, cut)) == Cells.cell(right, Nat.add(row, cut)) : Bool}:
  +a = U32.shrn(left, cut)
  +b = U32.shrn(right, cut)
  +source_a = Cells.cell(left, Nat.add(row, cut))
  +source_b = Cells.cell(right, Nat.add(row, cut))
  Equal.trans(Bool, source_a, Cells.cell(a, row), source_b,
    Equal.sym(Bool, Cells.cell(a, row), source_a, Index.shrn_cell_index(left, cut, row)),
    Equal.trans(Bool, Cells.cell(a, row), Cells.cell(b, row), source_b,
      Equal.cong(U32, Bool, mask => Cells.cell(mask, row), a, b, upper), Index.shrn_cell_index(right, cut, row)))

def same_at(+left: U32, +right: U32, +cut: Nat, +row: Nat,
  upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32},
  within: {Nat.is_le(cut, row) == True{} : Bool}) ->
  {Cells.cell(left, row) == Cells.cell(right, row) : Bool}:
  +last = Nat.sub(row, cut)
  +sum = Nat.add(last, cut)
  +at = Equal.trans(Nat, sum, Nat.add(cut, last), row, A.add_comm(last, cut), A.sub_partition(row, cut, within))
  Equal.trans(Bool, Cells.cell(left, row), Cells.cell(left, sum), Cells.cell(right, row),
    Equal.cong(Nat, Bool, r => Cells.cell(left, r), row, sum, Equal.sym(Nat, sum, row, at)),
    Equal.trans(Bool, Cells.cell(left, sum), Cells.cell(right, sum), Cells.cell(right, row),
      same_cell(left, right, cut, last, upper), Equal.cong(Nat, Bool, r => Cells.cell(right, r), sum, row, at)))

def with_mask(+left: U32, +right: U32, +mask: U32, +row: Nat,
  maybe_same: {Bool.and(Cells.cell(left, row), Cells.cell(mask, row)) ==
    Bool.and(Cells.cell(right, row), Cells.cell(mask, row)) : Bool}) ->
  {Cells.cell(U32.and(left, mask), row) == Cells.cell(U32.and(right, mask), row) : Bool}:
  +seen_right = Bool.and(Cells.cell(right, row), Cells.cell(mask, row))
  +seen_left = Bool.and(Cells.cell(left, row), Cells.cell(mask, row))
  +x = Cells.cell(U32.and(left, mask), row)
  +y = Cells.cell(U32.and(right, mask), row)
  Equal.trans(Bool, x, seen_left, y, Rows.cell_and(left, mask, row),
    Equal.trans(Bool, seen_left, seen_right, y, maybe_same, Equal.sym(Bool, y, seen_right, Rows.cell_and(right, mask, row))))

def and_right_zero(+a: Bool) -> {Bool.and(a, False{}) == False{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

def less_bound(+a: Nat, +b: Nat, +c: Nat,
  below: {Nat.is_lt(a, b) == True{} : Bool}, bound: {Nat.is_le(b, c) == True{} : Bool}) ->
  {Nat.is_lt(a, c) == True{} : Bool}:
  NatOrder.le_lt(1n+a, c, A.le_trans(1n+a, b, c, A.lt_succ_le(a, b, below), bound))

def absent_at(+a: Bool, +b: Bool, +mask: Bool, zero: {mask == False{} : Bool}) ->
  {Bool.and(a, mask) == Bool.and(b, mask) : Bool}:
  %Equal.sym(Bool, mask, False{}, zero) : {Bool.and(a, _) == Bool.and(b, _) : Bool}
  Equal.trans(Bool, Bool.and(a, False{}), False{}, Bool.and(b, False{}),
    and_right_zero(a), Equal.sym(Bool, Bool.and(b, False{}), False{}, and_right_zero(b)))

def masked_at(+left: U32, +right: U32, +mask: U32, +cut: Nat, +row: Nat,
  +upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}, +low: {Nat.is_le(cut, U32.ctz(mask)) == True{} : Bool},
  side: Order.RowCut(row, cut)) ->
  {Cells.cell(U32.and(left, mask), row) == Cells.cell(U32.and(right, mask), row) : Bool}:
  match side:
    case Inl{below}:
      +limit = U32.ctz(mask)
      +under = less_bound(row, cut, limit, below, low)
      +zero = Scan.below(mask, row, under)
      with_mask(left, right, mask, row, absent_at(Cells.cell(left, row), Cells.cell(right, row), Cells.cell(mask, row), zero))
    case Inr{above}:
      with_mask(left, right, mask, row,
        Equal.cong(Bool, Bool, bit => Bool.and(bit, Cells.cell(mask, row)),
          Cells.cell(left, row), Cells.cell(right, row), same_at(left, right, cut, row, upper, above)))

def equal_u32(+a: U32, +b: U32, bits: @+row: Nat -> {Cells.cell(a, row) == Cells.cell(b, row) : Bool}) -> {a == b : U32}:
  match a b:
    case U32{+left} U32{+right}: WordEq.u32(left, right, equal_from(32n, left, right, compare_words(32n, left, right), bits))

def Laws.codec_roof_fit_above_cut(left, right, sprite, cut, height, upper, bottom):
  +a = U32.and(left, sprite)
  +b = U32.and(right, sprite)
  +agree = equal_u32(a, b, (+row => masked_at(left, right, sprite, cut, row, upper, bottom, Order.cut(row, cut))))
  +left_height = Game.height(left)
  +right_height = Game.height(right)
  +same_mask = Bool.or(U32.is_zero(sprite), Bool.and(Nat.is_eq(left_height, Game.height(sprite)), U32.is_eq(b, sprite)))
  Equal.trans(Bool, Roof.lane_ok(left, sprite), same_mask, Roof.lane_ok(right, sprite),
    Equal.cong(U32, Bool, cells => Bool.or(U32.is_zero(sprite), Bool.and(Nat.is_eq(left_height, Game.height(sprite)), U32.is_eq(cells, sprite))),
      a, b, agree),
    Equal.cong(Nat, Bool, h => Bool.or(U32.is_zero(sprite), Bool.and(Nat.is_eq(h, Game.height(sprite)), U32.is_eq(b, sprite))),
      left_height, right_height, height))

def shifted_and_at(+left: U32, +right: U32, +mask: U32, +cut: Nat, +row: Nat,
  upper: {U32.shrn(left, cut) == U32.shrn(right, cut) : U32}) ->
  {Cells.cell(U32.shrn(U32.and(left, mask), cut), row) ==
    Cells.cell(U32.shrn(U32.and(right, mask), cut), row) : Bool}:
  +a = U32.and(left, mask)
  +b = U32.and(right, mask)
  +source = Nat.add(row, cut)
  +at_a = Cells.cell(a, source)
  +at_b = Cells.cell(b, source)
  +sa = Cells.cell(U32.shrn(a, cut), row)
  +sb = Cells.cell(U32.shrn(b, cut), row)
  Equal.trans(Bool, sa, at_a, sb, Index.shrn_cell_index(a, cut, row),
    Equal.trans(Bool, at_a, at_b, sb,
      with_mask(left, right, mask, source,
        Equal.cong(Bool, Bool, bit => Bool.and(bit, Cells.cell(mask, source)), Cells.cell(left, source), Cells.cell(right, source),
          same_cell(left, right, cut, row, upper))),
      Equal.sym(Bool, sb, at_b, Index.shrn_cell_index(b, cut, row))))

def compare_zero(+cut: Nat, +boundary: Nat, above: {Nat.is_lt(cut, boundary) == True{} : Bool}) ->
  {Nat.cmp(0n, Nat.sub(boundary, cut)) == LT{} : Cmp}:
  match cut boundary:
    case 0n 1n+n: {==}
    case 1n+c 1n+n: compare_zero(c, n, above)
    case _ 0n: Empty.absurd({EQ{} == LT{} : Cmp}, A.false_true(above))

def compare_upper(+cut: Nat, +height: Nat, +boundary: Nat, above: {Nat.is_lt(cut, boundary) == True{} : Bool}) ->
  {Nat.cmp(height, boundary) == Nat.cmp(Nat.sub(height, cut), Nat.sub(boundary, cut)) : Cmp}:
  match cut height boundary:
    case 0n h b:
      %Equal.sym(Nat, Nat.sub(h, 0n), h, A.sub_zero(h)) : {Nat.cmp(h, b) == Nat.cmp(_, Nat.sub(b, 0n)) : Cmp}
      %Equal.sym(Nat, Nat.sub(b, 0n), b, A.sub_zero(b)) : {Nat.cmp(h, b) == Nat.cmp(h, _) : Cmp}
      {==}
    case 1n+c 0n 0n: {==}
    case 1n+c 1n+h 0n: Empty.absurd({GT{} == Nat.cmp(Nat.sub(h, c), 0n) : Cmp}, A.false_true(above))
    case 1n+c 0n 1n+b:
      Equal.sym(Cmp, Nat.cmp(0n, Nat.sub(b, c)), LT{}, compare_zero(c, b, above))
    case 1n+c 1n+h 1n+b: compare_upper(c, h, b, above)

def compare_kept(+column: U32, +cut: Nat, +contact: Nat, above: {Nat.is_lt(cut, contact) == True{} : Bool}) ->
  {Nat.cmp(Game.height(column), contact) ==
    Nat.cmp(Game.height(U32.shrn(column, cut)), Nat.sub(contact, cut)) : Cmp}:
  +h = Game.height(column)
  +wanted = Nat.sub(contact, cut)
  Equal.trans(Cmp, Nat.cmp(h, contact), Nat.cmp(Nat.sub(h, cut), wanted),
    Nat.cmp(Game.height(U32.shrn(column, cut)), wanted), compare_upper(cut, h, contact, above),
    Equal.cong(Nat, Cmp, height => Nat.cmp(height, wanted), Nat.sub(h, cut), Game.height(U32.shrn(column, cut)),
      Equal.sym(Nat, Game.height(U32.shrn(column, cut)), Nat.sub(h, cut), Height.shrn(cut, column))))

def Laws.codec_roof_contact_above_cut(left, right, sprite, cut, contact, upper, above):
  +mask = U32.not(sprite)
  +a = U32.and(left, mask)
  +b = U32.and(right, mask)
  +ra = U32.shrn(a, cut)
  +rb = U32.shrn(b, cut)
  +wanted = Nat.sub(contact, cut)
  +from_left = Nat.cmp(Game.height(a), contact)
  +from_right = Nat.cmp(Game.height(b), contact)
  +short_left = Nat.cmp(Game.height(ra), wanted)
  +short_right = Nat.cmp(Game.height(rb), wanted)
  Equal.trans(Cmp, from_left, short_left, from_right, compare_kept(a, cut, contact, above),
    Equal.trans(Cmp, short_left, short_right, from_right,
      Equal.cong(U32, Cmp, column => Nat.cmp(Game.height(column), wanted), ra, rb,
        equal_u32(ra, rb, (+row => shifted_and_at(left, right, mask, cut, row, upper)))),
      Equal.sym(Cmp, from_right, short_right, compare_kept(b, cut, contact, above))))
