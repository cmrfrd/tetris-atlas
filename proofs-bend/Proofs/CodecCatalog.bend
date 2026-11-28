import Base
import ../Examples/EmitCodecCatalog.bend as Examples
import ./BoardCodec.bend as CheckedRank
import ./CodecOptimization.bend as Optimization
import ./BoardCodecLaws.bend as Rank
import ./CodecCatalogLaws.bend as Laws
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as C

def store_verified(~rule: C.Key -> +List<Bool> -> Bool, +key: C.Key, +valid: Bool, +tail: +List<C.Entry>,
  known: {C.valid(key) == valid : Bool}, checked: Laws.Catalogued(~rule, tail)) ->
  Laws.Catalogued(~rule, C.add_table(~rule, key, valid, unit => tail)):
  match valid:
    case False{}: checked
    case True{}: ((known, {==}), checked)

def Laws.codec_catalog_precompute_exact(rule, keys):
  match keys:
    case Nil{}: Unit{}
    case Con{+key, +rest}:
      store_verified(~rule, key, C.valid(key), C.precompute(~rule, rest), {==}, Laws.codec_catalog_precompute_exact(~rule, rest))

def use_verified(~rule: C.Key -> +List<Bool> -> Bool, +key: C.Key, +stored: C.Key, +table: Board.Table<C.width(stored)>,
  +matched: Maybe<&2, {stored == key : C.Key}>, +tail: Maybe<&2, C.Selection<key>>,
  at_head: Laws.Source(~rule, stored, table), later: Laws.Selected(~rule, key, tail)) ->
  Laws.Selected(~rule, key, C.use_table(key, C.Entry{stored, table}, matched, unit => tail)):
  match matched:
    case None{}: later
    case Some{same}: at_head

def Laws.codec_catalog_lookup_exact(rule, key, entries, checked):
  match entries:
    case Nil{}: Unit{}
    case Con{C.Entry{+stored, +table}, +rest}:
      (head, tail) = checked
      use_verified(~rule, key, stored, table, C.matching_key(stored, key), C.lookup(key, rest),
        head, Laws.codec_catalog_lookup_exact(~rule, key, rest, tail))

def nat_refl(+n: Nat) -> {C.equal_nat(n, n) == Some{{==}} : Maybe<&2, {n == n : Nat}>}:
  match n:
    case 0n: {==}
    case 1n+k:
      %Equal.sym(Maybe<&2, {k == k : Nat}>, C.equal_nat(k, k), Some{{==}}, nat_refl(k)) :
        {C.lift_nat(k, k, _) == Some{{==}} : Maybe<&2, {1n+k == 1n+k : Nat}>}
      {==}

def game_refl(+game: C.TetrisConfig) ->
  {C.matching_game(game, game) == Some{{==}} : Maybe<&2, {game == game : C.TetrisConfig}>}:
  C.Dimensions{+a, +b} = game
  %Equal.sym(Maybe<&2, {a == a : Nat}>, C.equal_nat(a, a), Some{{==}}, nat_refl(a)) :
    {C.equal_game(a, b, a, b, _, C.equal_nat(b, b)) == Some{{==}} : Maybe<&2, {C.Dimensions{a, b} == C.Dimensions{a, b} : C.TetrisConfig}>}
  %Equal.sym(Maybe<&2, {b == b : Nat}>, C.equal_nat(b, b), Some{{==}}, nat_refl(b)) :
    {C.equal_game(a, b, a, b, Some{{==}}, _) == Some{{==}} : Maybe<&2, {C.Dimensions{a, b} == C.Dimensions{a, b} : C.TetrisConfig}>}
  {==}

def key_refl(+key: C.Key) -> {C.matching_key(key, key) == Some{{==}} : Maybe<&2, {key == key : C.Key}>}:
  C.CodecKey{+game, +r, +h} = key
  %Equal.sym(Maybe<&2, {game == game : C.TetrisConfig}>, C.matching_game(game, game), Some{{==}}, game_refl(game)) :
    {C.equal_key(game, r, h, game, r, h, _, C.equal_nat(r, r), C.equal_nat(h, h)) ==
      Some{{==}} : Maybe<&2, {C.CodecKey{game, r, h} == C.CodecKey{game, r, h} : C.Key}>}
  %Equal.sym(Maybe<&2, {r == r : Nat}>, C.equal_nat(r, r), Some{{==}}, nat_refl(r)) :
    {C.equal_key(game, r, h, game, r, h, Some{{==}}, _, C.equal_nat(h, h)) ==
      Some{{==}} : Maybe<&2, {C.CodecKey{game, r, h} == C.CodecKey{game, r, h} : C.Key}>}
  %Equal.sym(Maybe<&2, {h == h : Nat}>, C.equal_nat(h, h), Some{{==}}, nat_refl(h)) :
    {C.equal_key(game, r, h, game, r, h, Some{{==}}, Some{{==}}, _) ==
      Some{{==}} : Maybe<&2, {C.CodecKey{game, r, h} == C.CodecKey{game, r, h} : C.Key}>}
  {==}

def Laws.codec_catalog_lookup_same_head(key, table, rest):
  %Equal.sym(Maybe<&2, {key == key : C.Key}>, C.matching_key(key, key), Some{{==}}, key_refl(key)) :
    {C.use_table(key, C.Entry{key, table}, _, unit => C.lookup(key, rest)) == Some{C.Found{C.Entry{key, table}, {==}}} : Maybe<&2, C.Selection<key>>}
  {==}

def Laws.codec_catalog_lookup_skip(key, stored, table, rest, distinct):
  %Equal.sym(Maybe<&2, {stored == key : C.Key}>, C.matching_key(stored, key), None{}, distinct) :
    {C.use_table(key, C.Entry{stored, table}, _, unit => C.lookup(key, rest)) == C.lookup(key, rest) : Maybe<&2, C.Selection<key>>}
  {==}

def invalid_head(+key: C.Key, +stored: C.Key, compared: Maybe<&2, {stored == key : C.Key}>) ->
  {C.key_present(key, stored, compared, False{}) == False{} : Bool}:
  match compared:
    case None{}: {==}
    case Some{same}: {==}

def valid_head(+key: C.Key, +stored: C.Key, +table: Board.Table<C.width(stored)>,
  +compared: Maybe<&2, {stored == key : C.Key}>, +tail: Maybe<&2, C.Selection<key>>) ->
  {C.present(key, C.use_table(key, C.Entry{stored, table}, compared, unit => tail)) ==
    Bool.or(C.key_present(key, stored, compared, True{}), C.present(key, tail)) : Bool}:
  match compared:
    case None{}: {==}
    case Some{same}: {==}

def add_presence(~rule: C.Key -> +List<Bool> -> Bool, +key: C.Key, +stored: C.Key, +valid: Bool, +tail: +List<C.Entry>) ->
  {C.present(key, C.lookup(key, C.add_table(~rule, stored, valid, unit => tail))) ==
    Bool.or(C.key_present(key, stored, C.matching_key(stored, key), valid), C.present(key, C.lookup(key, tail))) : Bool}:
  match valid:
    case False{}:
      %Equal.sym(Bool, C.key_present(key, stored, C.matching_key(stored, key), False{}), False{},
        invalid_head(key, stored, C.matching_key(stored, key))) :
        {C.present(key, C.lookup(key, tail)) == Bool.or(_, C.present(key, C.lookup(key, tail))) : Bool}
      {==}
    case True{}:
      valid_head(key, stored, Board.build(~C.Key, ~rule, C.width(stored), stored, []),
        C.matching_key(stored, key), C.lookup(key, tail))

def Laws.codec_catalog_requested_exact(rule, key, keys):
  match keys:
    case Nil{}: {==}
    case Con{+stored, +rest}:
      +entries = C.precompute(~rule, rest)
      +head = C.key_present(key, stored, C.matching_key(stored, key), C.valid(stored))
      +tail = C.present(key, C.lookup(key, entries))
      +expected = C.requested(key, rest)
      Equal.trans(Bool, C.present(key, C.lookup(key, C.add_table(~rule, stored, C.valid(stored), unit => entries))),
        Bool.or(head, tail), Bool.or(head, expected), add_presence(~rule, key, stored, C.valid(stored), entries),
        Equal.cong(Bool, Bool, found => Bool.or(head, found), tail, expected, Laws.codec_catalog_requested_exact(~rule, key, rest)))

def typed_rank(~key: C.Key, ~slot: C.Selection<key>, +board: C.Board(key), result: Maybe<&2, Nat>,
  exact: Rank.Encoding(C.width(key), C.table_for(key, slot), board, result)) ->
  Laws.Encodes(~key, ~slot, board, C.attach(key, result)):
  match result:
    case None{}: exact
    case Some{index}: exact

def Laws.codec_catalog_encode_exact(key, slot, board, counted):
  +n = C.width(key)
  +table = C.table_for(key, slot)
  typed_rank(~key, ~slot, board, Board.rank(n, table, board), Rank.board_codec_rank_exact(n, table, board, counted))

def typed_select(~key: C.Key, ~slot: C.Selection<key>, +index: Nat, result: Maybe<&2, C.Board(key)>,
  exact: Rank.Decoding(C.width(key), C.table_for(key, slot), index, result)) ->
  Laws.Decodes(~key, ~slot, index, result):
  match result:
    case None{}: exact
    case Some{+board}:
      (bound, back) = exact
      (bound, Equal.cong(Maybe<&2, Nat>, Maybe<&2, C.BoardId<key>>, raw => C.attach(key, raw),
        Board.rank(C.width(key), C.table_for(key, slot), board), Some{index}, back))

def Laws.codec_catalog_decode_exact(key, slot, index, counted):
  +n = C.width(key)
  +table = C.table_for(key, slot)
  typed_select(~key, ~slot, index, Board.select(n, table, index), Rank.board_codec_select_exact(n, table, index, counted))
