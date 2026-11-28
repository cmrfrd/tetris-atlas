import Base
import ./Arithmetic.bend as A
import ./BoardCodec.bend as Checked
import ../Examples/CodecOptimization.bend as Examples
import ./BoardCodecLaws.bend as Rank
import ./CodecOptimizationLaws.bend as Laws
import ./Equality.bend as E
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecPrefix.bend as P

# The counted full tree is determined by its fixed-order language.

def equal_bits(+a: Bool, +b: Bool, checked: {Laws.same_bit(a, b) == True{} : Bool}) -> {a == b : Bool}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: Empty.absurd({False{} == True{} : Bool}, A.false_true(checked))
    case True{} False{}: Empty.absurd({True{} == False{} : Bool}, A.false_true(checked))
    case True{} True{}: {==}

def same_fork(-n: Nat, +az: C.Table<n>, +ao: C.Table<n>, bz: C.Table<n>, bo: C.Table<n>,
  zero: {az == bz : C.Table<n>}, one: {ao == bo : C.Table<n>}) ->
  {C.fork(n, az, ao) == C.fork(n, bz, bo) : C.Table<1n+n>}:
  %zero : {C.fork(n, az, ao) == C.fork(n, _, bo) : C.Table<1n+n>}
  %one : {C.fork(n, az, ao) == C.fork(n, az, _) : C.Table<1n+n>}
  {==}

def Laws.codec_counted_language_unique(n, left, right, left_ok, right_ok, shared):
  match n left right:
    case 0n C.Table{ac, +a} C.Table{bc, +b}:
      %Equal.sym(Nat, ac, C.size(a), left_ok) : {C.Table{_, a} == C.Table{bc, b} : C.Table<0n>}
      %Equal.sym(Nat, bc, C.size(b), right_ok) : {C.leaf(a) == C.Table{_, b} : C.Table<0n>}
      Equal.cong(Bool, C.Table<0n>, bit => C.leaf(bit), a, b, equal_bits(a, b, shared))
    case 1n+k C.Table{ac, C.Fork{+az, +ao}} C.Table{bc, C.Fork{+bz, +bo}}:
      (at, zl, ol) = left_ok
      (bt, zr, oright) = right_ok
      +first = Laws.same_leaves(k, az, bz)
      +last = Laws.same_leaves(k, ao, bo)
      +agreed = shared
      %Equal.sym(Nat, ac, Nat.add(C.count(k, az), C.count(k, ao)), at) :
        {C.Table{_, C.Fork{az, ao}} == C.Table{bc, C.Fork{bz, bo}} : C.Table<1n+k>}
      %Equal.sym(Nat, bc, Nat.add(C.count(k, bz), C.count(k, bo)), bt) :
        {C.fork(k, az, ao) == C.Table{_, C.Fork{bz, bo}} : C.Table<1n+k>}
      same_fork(k, az, ao, bz, bo,
        Laws.codec_counted_language_unique(k, az, bz, zl, zr, E.and_left(first, last, agreed)),
        Laws.codec_counted_language_unique(k, ao, bo, ol, oright, E.and_right(first, last, agreed)))

# A prefix moves to a suffix tree and adds a rank offset.

def no_offset(+rank: Maybe<&2, Nat>) -> {C.offset(0n, rank) == rank : Maybe<&2, Nat>}:
  match rank:
    case None{}: {==}
    case Some{id}: {==}

def offsets(+earlier: Nat, +later: Nat, +rank: Maybe<&2, Nat>) ->
  {C.offset(Nat.add(earlier, later), rank) == C.offset(earlier, C.offset(later, rank)) : Maybe<&2, Nat>}:
  match rank:
    case None{}: {==}
    case Some{+id}:
      Equal.cong(Nat, Maybe<&2, Nat>, j => Some{j}, Nat.add(Nat.add(earlier, later), id),
        Nat.add(earlier, Nat.add(later, id)), A.add_assoc(earlier, later, id))

def rank_shift(+n: Nat, +earlier: Nat, +jump: P.Jump<n>, +tail: Word(n)) ->
  {P.rank_tail(n, P.shift(n, earlier, jump), tail) ==
    C.offset(earlier, P.rank_tail(n, jump, tail)) : Maybe<&2, Nat>}:
  P.At{later, table} = jump
  offsets(earlier, later, C.rank(n, table, tail))

def Laws.codec_prefix_rank_exact(p, n, table, prefix, tail):
  match p table prefix:
    case 0n root WNil{}: no_offset(C.rank(n, root, tail))
    case 1n+k C.Table{total, C.Fork{zero, one}} WCon{False{}, more}:
      Laws.codec_prefix_rank_exact(k, n, zero, more, tail)
    case 1n+k C.Table{total, C.Fork{zero, +one}} WCon{True{}, +more}:
      +count = C.count(Nat.add(k, n), zero)
      +target = P.entry(k, n, one, more)
      +from_jump = P.rank_tail(n, target, tail)
      +from_tree = C.rank(Nat.add(k, n), one, P.join(k, n, more, tail))
      Equal.trans(Maybe<&2, Nat>, P.rank_tail(n, P.shift(n, count, target), tail), C.offset(count, from_jump), C.offset(count, from_tree),
        rank_shift(n, count, target, tail),
        Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, rank => C.offset(count, rank),
          from_jump, from_tree, Laws.codec_prefix_rank_exact(k, n, one, more, tail)))

def keep_counted(+n: Nat, before: Nat, entry: P.Jump<n>, checked: Rank.Counted(n, P.suffix(n, entry))) ->
  Rank.Counted(n, P.suffix(n, P.shift(n, before, entry))):
  P.At{offset, table} = entry
  checked

def Laws.codec_prefix_counts_exact(p, n, table, prefix, checked):
  match p table prefix:
    case 0n root WNil{}: checked
    case 1n+k C.Table{total, C.Fork{zero, one}} WCon{False{}, more}:
      (count, left, right) = checked
      Laws.codec_prefix_counts_exact(k, n, zero, more, left)
    case 1n+k C.Table{total, C.Fork{zero, +one}} WCon{True{}, +more}:
      (count, left, right) = checked
      keep_counted(n, C.count(Nat.add(k, n), zero), P.entry(k, n, one, more),
        Laws.codec_prefix_counts_exact(k, n, one, more, right))

def decoded_witness(+n: Nat, +table: C.Table<n>, +index: Nat, +tail: Word(n), result: Maybe<&2, Word(n)>,
  exact: Rank.Decoding(n, table, index, result), decoded: {result == Some{tail} : Maybe<&2, Word(n)>}) ->
  Rank.Decoding(n, table, index, Some{tail}):
  %decoded : Rank.Decoding(n, table, index, _)
  exact

def encoded_witness(+n: Nat, +table: C.Table<n>, +board: Word(n), +id: Nat, result: Maybe<&2, Nat>,
  exact: Rank.Encoding(n, table, board, result), ranked: {result == Some{id} : Maybe<&2, Nat>}) ->
  Rank.Encoding(n, table, board, Some{id}):
  %ranked : Rank.Encoding(n, table, board, _)
  exact

def rank_from_decoding(+n: Nat, +table: C.Table<n>, +id: Nat, +board: Word(n),
  exact: Rank.Decoding(n, table, id, Some{board})) ->
  {C.rank(n, table, board) == Some{id} : Maybe<&2, Nat>}:
  (bound, ranked) = exact
  ranked

def rank_for_decoded(+n: Nat, +table: C.Table<n>, +id: Nat, +board: Word(n),
  checked: Rank.Counted(n, table), exact: {C.select(n, table, id) == Some{board} : Maybe<&2, Word(n)>}) ->
  {C.rank(n, table, board) == Some{id} : Maybe<&2, Nat>}:
  rank_from_decoding(n, table, id, board,
    decoded_witness(n, table, id, board, C.select(n, table, id), Rank.board_codec_select_exact(n, table, id, checked), exact))

def select_from_encoding(+n: Nat, +table: C.Table<n>, +board: Word(n), +id: Nat,
  exact: Rank.Encoding(n, table, board, Some{id})) ->
  {C.select(n, table, id) == Some{board} : Maybe<&2, Word(n)>}:
  (admitted, bound, decoded) = exact
  decoded

def shift_rank(+n: Nat, +jump: P.Jump<n>, +board: Word(n), +id: Nat,
  ranked: {C.rank(n, P.suffix(n, jump), board) == Some{id} : Maybe<&2, Nat>}) ->
  {P.rank_tail(n, jump, board) == Some{Nat.add(P.base(n, jump), id)} : Maybe<&2, Nat>}:
  P.At{+offset, +table} = jump
  Equal.cong(Maybe<&2, Nat>, Maybe<&2, Nat>, result => C.offset(offset, result), C.rank(n, table, board), Some{id}, ranked)

def select_with_prefix(+p: Nat, +n: Nat, +table: C.Table<Nat.add(p, n)>, +prefix: Word(p), +tail: Word(n), +local: Nat,
  +counted: Rank.Counted(Nat.add(p, n), table),
  decoded: {C.select(n, P.suffix(n, P.entry(p, n, table, prefix)), local) == Some{tail} : Maybe<&2, Word(n)>}) ->
  {C.select(Nat.add(p, n), table, Nat.add(P.base(n, P.entry(p, n, table, prefix)), local)) ==
    Some{P.join(p, n, prefix, tail)} : Maybe<&2, Word(Nat.add(p, n))>}:
  +tail_ok = Laws.codec_prefix_counts_exact(p, n, table, prefix, counted)
  +width = Nat.add(p, n)
  +jump = P.entry(p, n, table, prefix)
  +board = P.join(p, n, prefix, tail)
  +global = Nat.add(P.base(n, jump), local)
  +full_rank = C.rank(width, table, board)
  +jump_rank = P.rank_tail(n, jump, tail)
  +selected_rank = {Some{global} : Maybe<&2, Nat>}
  +proved = Equal.trans(Maybe<&2, Nat>, full_rank, jump_rank, selected_rank,
    Equal.sym(Maybe<&2, Nat>, jump_rank, full_rank, Laws.codec_prefix_rank_exact(p, n, table, prefix, tail)),
    shift_rank(n, jump, tail, local, rank_for_decoded(n, P.suffix(n, jump), local, tail, tail_ok, decoded)))
  select_from_encoding(width, table, board, global,
    encoded_witness(width, table, board, global, full_rank, Rank.board_codec_rank_exact(width, table, board, counted), proved))

def Laws.codec_prefix_select_exact(p, n, table, prefix, tail, local, counted, decoded):
  select_with_prefix(p, n, table, prefix, tail, local, counted, decoded)

# Numeric minimum capacity of the dense ID interval.

def less_with_capacity(+index: Nat, +count: Nat, +capacity: Nat,
  inside: {Nat.is_lt(index, count) == True{} : Bool}, fit: {Nat.is_le(count, capacity) == True{} : Bool}) ->
  {Nat.is_lt(index, capacity) == True{} : Bool}:
  match index count capacity:
    case 0n 0n k: Empty.absurd({Nat.is_lt(0n, k) == True{} : Bool}, A.false_true(inside))
    case 0n 1n+x 0n: fit
    case 0n 1n+x 1n+y: {==}
    case 1n+i 0n k: Empty.absurd({Nat.is_lt(1n+i, k) == True{} : Bool}, A.false_true(inside))
    case 1n+i 1n+x 0n: fit
    case 1n+i 1n+x 1n+y: less_with_capacity(i, x, y, inside, fit)

def bound_from_encoding(+n: Nat, +table: C.Table<n>, +board: Word(n), +id: Nat,
  exact: Rank.Encoding(n, table, board, Some{id})) -> {Nat.is_lt(id, C.count(n, table)) == True{} : Bool}:
  (admitted, limit, decoded) = exact
  limit

def Laws.codec_dense_capacity_sufficient(n, table, board, id, capacity, counted, fits, ranked):
  +rank = C.rank(n, table, board)
  less_with_capacity(id, C.count(n, table), capacity,
    bound_from_encoding(n, table, board, id,
      encoded_witness(n, table, board, id, rank, Rank.board_codec_rank_exact(n, table, board, counted), ranked)), fits)

def overflow_witness(+n: Nat, +table: C.Table<n>, +capacity: Nat, result: Maybe<&2, Word(n)>,
  exact: Rank.Decoding(n, table, capacity, result), too_small: {Nat.is_lt(capacity, C.count(n, table)) == True{} : Bool}) ->
  Exists(Word(n), board => {C.rank(n, table, board) == Some{capacity} : Maybe<&2, Nat>}):
  match result:
    case None{}:
      +inside = Nat.is_lt(capacity, C.count(n, table))
      Empty.absurd(Exists(Word(n), board => {C.rank(n, table, board) == Some{capacity} : Maybe<&2, Nat>}),
        A.false_true(Equal.trans(Bool, False{}, inside, True{}, Equal.sym(Bool, inside, False{}, exact), too_small)))
    case Some{+board}: (board, rank_from_decoding(n, table, capacity, board, exact))

def Laws.codec_dense_capacity_necessary(n, table, capacity, counted, too_small):
  overflow_witness(n, table, capacity, C.select(n, table, capacity),
    Rank.board_codec_select_exact(n, table, capacity, counted), too_small)

# Restoring each omitted variable duplicates the language and its ranks.

def add_skipped_level(+n: Nat, +table: C.Table<n>, +checked: Rank.Counted(n, table)) ->
  Rank.Counted(1n+n, C.fork(n, table, table)):
  ({==}, checked, checked)

def Laws.codec_skip_counted(p, n, table, checked):
  match p:
    case 0n: checked
    case 1n+k:
      add_skipped_level(Nat.add(k, n), P.repeat(k, n, table), Laws.codec_skip_counted(k, n, table, checked))

def Laws.codec_skip_mass_exact(p, n, table):
  match p:
    case 0n: {==}
    case 1n+k:
      Equal.cong(Nat, Nat, count => Nat.add(count, count),
        C.count(Nat.add(k, n), P.repeat(k, n, table)), P.copies(k, C.count(n, table)), Laws.codec_skip_mass_exact(k, n, table))

def Laws.codec_skip_prefix_exact(p, n, table, prefix):
  match p prefix:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{}, tail}: Laws.codec_skip_prefix_exact(k, n, table, tail)
    case 1n+k WCon{True{}, +tail}:
      +left_count = C.count(Nat.add(k, n), P.repeat(k, n, table))
      +base = P.repeated_base(k, C.count(n, table), tail)
      +before = P.copies(k, C.count(n, table))
      +jump = P.entry(k, n, P.repeat(k, n, table), tail)
      Equal.trans(P.Jump<n>, P.shift(n, left_count, jump), P.At{Nat.add(left_count, base), table},
        P.At{Nat.add(before, base), table},
        Equal.cong(P.Jump<n>, P.Jump<n>, slot => P.shift(n, left_count, slot), jump, P.At{base, table},
          Laws.codec_skip_prefix_exact(k, n, table, tail)),
        Equal.cong(Nat, P.Jump<n>, count => P.At{Nat.add(count, base), table}, left_count, before, Laws.codec_skip_mass_exact(k, n, table)))
