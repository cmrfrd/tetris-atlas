import Base
import ./Arithmetic.bend as A
import ./BoardCodecLaws.bend as Laws
import ../Tetris/BoardCodec.bend as C

def Laws.board_codec_build_counted(D, rule, length, context, prefix):
  match length:
    case 0n: {==}
    case 1n+n:
      ({==}, Laws.board_codec_build_counted(~D, ~rule, n, context, Con{False{}, prefix}),
        Laws.board_codec_build_counted(~D, ~rule, n, context, Con{True{}, prefix}))

def leaf_fits(accepted: Bool) -> {Nat.is_le(C.size(accepted),1n) == True{} : Bool}:
  match accepted:
    case False{}: {==}
    case True{}: {==}

def Laws.board_codec_count_fits_words(length,table,counted):
  match length table:
    case 0n C.Table{+total,+bit}:
      A.le_left(C.size(bit),total,1n,Equal.sym(Nat,total,C.size(bit),counted),leaf_fits(bit))
    case 1n++k C.Table{+total,C.Fork{+zero,+one}}:
      (exact,zero_ok,one_ok) = counted
      +lo = C.count(k,zero)
      +hi = C.count(k,one)
      +sum = Nat.add(lo,hi)
      +limit = Nat.pow(2n,k)
      +combined = Nat.add(limit,limit)
      +next = Nat.pow(2n,1n+k)
      A.le_left(sum,total,next,Equal.sym(Nat,total,sum,exact),
        A.le_right(sum,combined,next,Equal.cong(Nat,Nat,Nat.add(limit),limit,Nat.add(limit,0n),
          Equal.sym(Nat,Nat.add(limit,0n),limit,A.add_zero(limit))),
          A.le_trans(sum,Nat.add(limit,hi),combined,A.add_right(lo,limit,hi,Laws.board_codec_count_fits_words(k,zero,zero_ok)),
            A.add_left(limit,hi,limit,Laws.board_codec_count_fits_words(k,one,one_ok)))))

def Laws.board_codec_build_domain(D, rule, length, context, prefix, board):
  match length board:
    case 0n WNil{}: {==}
    case 1n+n WCon{False{}, tail}: Laws.board_codec_build_domain(~D, ~rule, n, context, Con{False{}, prefix}, tail)
    case 1n+n WCon{True{}, tail}: Laws.board_codec_build_domain(~D, ~rule, n, context, Con{True{}, prefix}, tail)

# The two child intervals are [0, left) and [left, left + right).

def below_total(+left: Nat, +id: Nat, +right: Nat,
  below: {Nat.is_lt(id, left) == True{} : Bool}) ->
  {Nat.is_lt(id, Nat.add(left, right)) == True{} : Bool}:
  match left id:
    case 0n 0n: Empty.absurd({Nat.is_lt(0n, right) == True{} : Bool}, A.false_true(below))
    case 0n 1n+i: Empty.absurd({Nat.is_lt(1n+i, right) == True{} : Bool}, A.false_true(below))
    case 1n+l 0n: {==}
    case 1n+l 1n+i: below_total(l, i, right, below)

def shifted_bound(left: Nat, +id: Nat, +right: Nat) ->
  {Nat.is_lt(Nat.add(left, id), Nat.add(left, right)) == Nat.is_lt(id, right) : Bool}:
  match left:
    case 0n: {==}
    case 1n+l: shifted_bound(l, id, right)

def shifted_at_least(left: Nat, id: Nat) ->
  {Nat.is_lt(Nat.add(left, id), left) == False{} : Bool}:
  match left id:
    case 0n 0n: {==}
    case 0n 1n+i: {==}
    case 1n+l j: shifted_at_least(l, j)

def shifted_sub(left: Nat, id: Nat) -> {Nat.sub(Nat.add(left, id), left) == id : Nat}:
  match left id:
    case 0n 0n: {==}
    case 0n 1n+i: {==}
    case 1n+l j: shifted_sub(l, j)

def restore_offset(+left: Nat, +id: Nat, right: {Nat.is_lt(id, left) == False{} : Bool}) ->
  {Nat.add(left, Nat.sub(id, left)) == id : Nat}:
  match left id:
    case 0n 0n: {==}
    case 0n 1n+i: {==}
    case 1n+l 0n:
      Empty.absurd({Nat.add(1n+l, Nat.sub(0n, 1n+l)) == 0n : Nat},
        A.false_true(Equal.sym(Bool, True{}, False{}, right)))
    case 1n+l 1n+i:
      Equal.cong(Nat, Nat, n => 1n+n, Nat.add(l, Nat.sub(i, l)), i, restore_offset(l, i, right))

def unshift_bound(+left: Nat, +id: Nat, +limit: Nat, right: {Nat.is_lt(id, left) == False{} : Bool}) ->
  {Nat.is_lt(id, Nat.add(left, limit)) == Nat.is_lt(Nat.sub(id, left), limit) : Bool}:
  +suffix = Nat.sub(id, left)
  +limit_sum = Nat.add(left, limit)
  +shifted = Nat.add(left, suffix)
  Equal.trans(Bool, Nat.is_lt(id, limit_sum), Nat.is_lt(shifted, limit_sum), Nat.is_lt(suffix, limit),
    Equal.cong(Nat, Bool, i => Nat.is_lt(i, limit_sum), id, shifted,
      Equal.sym(Nat, shifted, id, restore_offset(left, id, right))),
    shifted_bound(left, suffix, limit))

def route_zero(+left: Nat, +id: Nat, below: {Nat.is_lt(id, left) == True{} : Bool}) ->
  {C.route(left, id) == C.GoZero{id} : C.Route}:
  %Equal.sym(Bool, Nat.is_lt(id, left), True{}, below) : {C.route_if(_, left, id) == C.GoZero{id} : C.Route}
  {==}

def route_one(+left: Nat, +id: Nat) -> {C.route(left, Nat.add(left, id)) == C.GoOne{id} : C.Route}:
  %Equal.sym(Bool, Nat.is_lt(Nat.add(left, id), left), False{}, shifted_at_least(left, id)) :
    {C.route_if(_, left, Nat.add(left, id)) == C.GoOne{id} : C.Route}
  Equal.cong(Nat, C.Route, n => C.GoOne{n}, Nat.sub(Nat.add(left, id), left), id, shifted_sub(left, id))

def select_at_zero(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +id: Nat,
  below: {Nat.is_lt(id, C.count(n, zero)) == True{} : Bool}) ->
  {C.select(1n+n, C.fork(n, zero, one), id) == C.prepend(n, False{}, C.select(n, zero, id)) : Maybe<&2, Word(1n+n)>}:
  Equal.cong(C.Route, Maybe<&2, Word(1n+n)>,
    side => C.select_branch(n, side, i => C.select(n, zero, i), i => C.select(n, one, i)),
    C.route(C.count(n, zero), id), C.GoZero{id}, route_zero(C.count(n, zero), id, below))

def select_at_one(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +id: Nat) ->
  {C.select(1n+n, C.fork(n, zero, one), Nat.add(C.count(n, zero), id)) ==
    C.prepend(n, True{}, C.select(n, one, id)) : Maybe<&2, Word(1n+n)>}:
  +left = C.count(n, zero)
  Equal.cong(C.Route, Maybe<&2, Word(1n+n)>,
    side => C.select_branch(n, side, i => C.select(n, zero, i), i => C.select(n, one, i)),
    C.route(left, Nat.add(left, id)), C.GoOne{id}, route_one(left, id))

def wrap_decode(+n: Nat, +bit: Bool, +table: C.Table<n>, +id: Nat, +board: Word(n),
  exact: {C.select(n, table, id) == Some{board} : Maybe<&2, Word(n)>}) ->
  {C.prepend(n, bit, C.select(n, table, id)) == Some{WCon{bit, board}} : Maybe<&2, Word(1n+n)>}:
  Equal.cong(Maybe<&2, Word(n)>, Maybe<&2, Word(1n+n)>, word => C.prepend(n, bit, word),
    C.select(n, table, id), Some{board}, exact)

def rank_zero(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +board: Word(n), result: Maybe<&2, Nat>,
  exact: Laws.Encoding(n, zero, board, result)) ->
  Laws.Encoding(1n+n, C.fork(n, zero, one), WCon{False{}, board}, result):
  match result:
    case None{}: exact
    case Some{+id}:
      (admit, +below, inverse) = exact
      +selected = C.select(1n+n, C.fork(n, zero, one), id)
      +wrapped = C.prepend(n, False{}, C.select(n, zero, id))
      (admit, below_total(C.count(n, zero), id, C.count(n, one), below),
        Equal.trans(Maybe<&2, Word(1n+n)>, selected, wrapped, Some{WCon{False{}, board}},
          select_at_zero(n, zero, one, id, below), wrap_decode(n, False{}, zero, id, board, inverse)))

def rank_one(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +board: Word(n), result: Maybe<&2, Nat>,
  exact: Laws.Encoding(n, one, board, result)) ->
  Laws.Encoding(1n+n, C.fork(n, zero, one), WCon{True{}, board}, C.offset(C.count(n, zero), result)):
  match result:
    case None{}: exact
    case Some{+id}:
      (admit, below, inverse) = exact
      +left = C.count(n, zero)
      +right = C.count(n, one)
      +shifted = Nat.add(left, id)
      +selected = C.select(1n+n, C.fork(n, zero, one), shifted)
      +wrapped = C.prepend(n, True{}, C.select(n, one, id))
      (admit, Equal.trans(Bool, Nat.is_lt(shifted, Nat.add(left, right)), Nat.is_lt(id, right), True{},
        shifted_bound(left, id, right), below),
        Equal.trans(Maybe<&2, Word(1n+n)>, selected, wrapped, Some{WCon{True{}, board}},
          select_at_one(n, zero, one, id), wrap_decode(n, True{}, one, id, board, inverse)))

def rank_exact(+n: Nat, +table: C.Table<n>, +board: Word(n), checked: Laws.Counted(n, table)) ->
  Laws.Encoding(n, table, board, C.rank(n, table, board)):
  match n table board:
    case 0n C.Table{+total, False{}} WNil{}: {==}
    case 0n C.Table{+total, True{}} WNil{}:
      %Equal.sym(Nat, total, 1n, checked) : Laws.Encoding(0n, C.Table{_, True{}}, WNil{}, Some{0n})
      ({==}, {==}, {==})
    case 1n+k C.Table{+total, C.Fork{+zero, +one}} WCon{False{}, +tail}:
      (sum, left, right) = checked
      %Equal.sym(Nat, total, Nat.add(C.count(k, zero), C.count(k, one)), sum) :
        Laws.Encoding(1n+k, C.Table{_, C.Fork{zero, one}}, WCon{False{}, tail}, C.rank(k, zero, tail))
      rank_zero(k, zero, one, tail, C.rank(k, zero, tail), rank_exact(k, zero, tail, left))
    case 1n+k C.Table{+total, C.Fork{+zero, +one}} WCon{True{}, +tail}:
      (sum, left, right) = checked
      %Equal.sym(Nat, total, Nat.add(C.count(k, zero), C.count(k, one)), sum) :
        Laws.Encoding(1n+k, C.Table{_, C.Fork{zero, one}}, WCon{True{}, tail}, C.offset(C.count(k, zero), C.rank(k, one, tail)))
      rank_one(k, zero, one, tail, C.rank(k, one, tail), rank_exact(k, one, tail, right))

def Laws.board_codec_rank_exact(length, table, board, checked):
  rank_exact(length, table, board, checked)

def select_zero(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +id: Nat,
  below: {Nat.is_lt(id, C.count(n, zero)) == True{} : Bool}, result: Maybe<&2, Word(n)>,
  exact: Laws.Decoding(n, zero, id, result)) ->
  Laws.Decoding(1n+n, C.fork(n, zero, one), id, C.prepend(n, False{}, result)):
  match result:
    case None{}:
      Empty.absurd({Nat.is_lt(id, Nat.add(C.count(n, zero), C.count(n, one))) == False{} : Bool},
        A.false_true(Equal.trans(Bool, False{}, Nat.is_lt(id, C.count(n, zero)), True{},
          Equal.sym(Bool, Nat.is_lt(id, C.count(n, zero)), False{}, exact), below)))
    case Some{board}:
      (in_range, inverse) = exact
      (below_total(C.count(n, zero), id, C.count(n, one), below), inverse)

def select_one(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +id: Nat,
  +at_least: {Nat.is_lt(id, C.count(n, zero)) == False{} : Bool}, result: Maybe<&2, Word(n)>,
  exact: Laws.Decoding(n, one, Nat.sub(id, C.count(n, zero)), result)) ->
  Laws.Decoding(1n+n, C.fork(n, zero, one), id, C.prepend(n, True{}, result)):
  match result:
    case None{}:
      +left = C.count(n, zero)
      +right = C.count(n, one)
      +suffix = Nat.sub(id, left)
      Equal.trans(Bool, Nat.is_lt(id, Nat.add(left, right)), Nat.is_lt(suffix, right), False{},
        unshift_bound(left, id, right, at_least), exact)
    case Some{+board}:
      (in_range, inverse) = exact
      +left = C.count(n, zero)
      +right = C.count(n, one)
      +suffix = Nat.sub(id, left)
      +full_check = Nat.is_lt(id, Nat.add(left, right))
      +above = C.offset(left, C.rank(n, one, board))
      (Equal.trans(Bool, full_check, Nat.is_lt(suffix, right), True{}, unshift_bound(left, id, right, at_least), in_range),
        Equal.trans(Maybe<&2, Nat>, above, Some{Nat.add(left, suffix)}, Some{id},
          Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, rank => C.offset(left, rank),
            C.rank(n, one, board), Some{suffix}, inverse),
          Equal.cong(Nat, Maybe<&2, Nat>, rank => Some{rank}, Nat.add(left, suffix), id, restore_offset(left, id, at_least))))

def select_fork(+n: Nat, +zero: C.Table<n>, +one: C.Table<n>, +id: Nat, +left: Bool,
  route: {Nat.is_lt(id, C.count(n, zero)) == left : Bool},
  decode_zero: @+index: Nat -> Laws.Decoding(n, zero, index, C.select(n, zero, index)),
  decode_one: @+index: Nat -> Laws.Decoding(n, one, index, C.select(n, one, index))) ->
  Laws.Decoding(1n+n, C.fork(n, zero, one), id,
    C.select_branch(n, C.route_if(left, C.count(n, zero), id), i => C.select(n, zero, i), i => C.select(n, one, i))):
  match left:
    case True{}: select_zero(n, zero, one, id, route, C.select(n, zero, id), decode_zero(id))
    case False{}:
      +suffix = Nat.sub(id, C.count(n, zero))
      select_one(n, zero, one, id, route, C.select(n, one, suffix), decode_one(suffix))

def reject_leaf(id: Nat) -> Laws.Decoding(0n, C.leaf(False{}), id, C.leaf_select(False{}, id)):
  match id:
    case 0n: {==}
    case 1n+k: {==}

def above_one(k: Nat) -> {Nat.is_lt(1n+k, 1n) == False{} : Bool}:
  match k:
    case 0n: {==}
    case 1n+tail: {==}

def select_exact(+n: Nat, +table: C.Table<n>, +id: Nat, checked: Laws.Counted(n, table)) ->
  Laws.Decoding(n, table, id, C.select(n, table, id)):
  match n table id:
    case 0n C.Table{+total, False{}} +index:
      %Equal.sym(Nat, total, 0n, checked) : Laws.Decoding(0n, C.Table{_, False{}}, index, C.leaf_select(False{}, index))
      reject_leaf(index)
    case 0n C.Table{+total, True{}} 0n:
      %Equal.sym(Nat, total, 1n, checked) : Laws.Decoding(0n, C.Table{_, True{}}, 0n, Some{WNil{}})
      ({==}, {==})
    case 0n C.Table{+total, True{}} 1n+k:
      %Equal.sym(Nat, total, 1n, checked) : Laws.Decoding(0n, C.Table{_, True{}}, 1n+k, None{})
      above_one(k)
    case 1n+k C.Table{+total, C.Fork{+zero, +one}} +index:
      (sum, zero_ok, one_ok) = checked
      +side = Nat.is_lt(index, C.count(k, zero))
      %Equal.sym(Nat, total, Nat.add(C.count(k, zero), C.count(k, one)), sum) :
        Laws.Decoding(1n+k, C.Table{_, C.Fork{zero, one}}, index,
          C.select_branch(k, C.route(C.count(k, zero), index), i => C.select(k, zero, i), i => C.select(k, one, i)))
      select_fork(k, zero, one, index, side, {==},
        +j => select_exact(k, zero, j, zero_ok), +j => select_exact(k, one, j, one_ok))

def Laws.board_codec_select_exact(length, table, id, checked):
  select_exact(length, table, id, checked)
