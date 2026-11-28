import Base
import ./BoardCodecLaws.bend as Rank
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecCatalog.bend as C

# 21. Board codec configuration and snapshots

def Source(~rule: C.Key -> +List<Bool> -> Bool, +key: C.Key, table: Board.Table<C.width(key)>) -> Type:
  {C.valid(key) == True{} : Bool} &
  {table == Board.build(~C.Key, ~rule, C.width(key), key, []) : Board.Table<C.width(key)>}

def Catalogued(~rule: C.Key -> +List<Bool> -> Bool, entries: +List<C.Entry>) -> Type:
  match entries:
    case Nil{}: Unit
    case Con{C.Entry{key, table}, rest}: Source(~rule, key, table) & Catalogued(~rule, rest)

def Selected(~rule: C.Key -> +List<Bool> -> Bool, +key: C.Key,
  loaded: Maybe<&2, C.Selection<key>>) -> Type:
  match loaded:
    case None{}: Unit
    case Some{C.Found{C.Entry{stored, table}, same}}: Source(~rule, stored, table)

# Guarantees: every emitted table has supported dimensions and was built for its stored complete key and supplied rule.
# Why it matters: the precomputation cannot mix row and hole budgets or publish an invalid geometry.
law codec_catalog_precompute_exact:
  for ~rule: C.Key -> +List<Bool> -> Bool
  for +keys: +List<C.Key>
  Catalogued(~rule, C.precompute(~rule, keys))

# Guarantees: a lookup in a verified catalog either has no table or returns the exact build for the requested complete key.
# Why it matters: a same-width table for a different height, game geometry, or hole budget cannot substitute for the requested one.
law codec_catalog_lookup_exact:
  for ~rule: C.Key -> +List<Bool> -> Bool
  for +key: C.Key
  for +entries: +List<C.Entry>
  for checked: Catalogued(~rule, entries)
  Selected(~rule, key, C.lookup(key, entries))

# Guarantees: the first entry wins when its key is exactly the requested key.
# Why it matters: lookup finds a present matching entry and behaves deterministically with duplicates.
law codec_catalog_lookup_same_head:
  for +key: C.Key
  for +table: Board.Table<C.width(key)>
  for +rest: +List<C.Entry>
  {C.lookup(key, Con{C.Entry{key, table}, rest}) == Some{C.Found{C.Entry{key, table}, {==}}} : Maybe<&2, C.Selection<key>>}

# Guarantees: if the comparison rejects the first key, lookup continues with the remaining entries unchanged.
# Why it matters: missing or different keys do not silently fall back to the wrong dimensions.
law codec_catalog_lookup_skip:
  for +key: C.Key
  for +stored: C.Key
  for +table: Board.Table<C.width(stored)>
  for +rest: +List<C.Entry>
  for distinct: {C.matching_key(stored, key) == None{} : Maybe<&2, {stored == key : C.Key}>}
  {C.lookup(key, Con{C.Entry{stored, table}, rest}) == C.lookup(key, rest) : Maybe<&2, C.Selection<key>>}


# Guarantees: a precomputed catalog has a selection exactly when the supplied request list contains that valid key.
# Why it matters: a catalog that silently drops all requests cannot satisfy the build contract.
law codec_catalog_requested_exact:
  for ~rule: C.Key -> +List<Bool> -> Bool
  for +key: C.Key
  for +keys: +List<C.Key>
  {C.present(key, C.lookup(key, C.precompute(~rule, keys))) == C.requested(key, keys) : Bool}


def Encodes(~key: C.Key, ~slot: C.Selection<key>, +board: C.Board(key), result: Maybe<&2, C.BoardId<key>>) -> Type:
  match result:
    case None{}:
      {Board.accepted(C.width(key), C.table_for(key, slot), board) == False{} : Bool}
    case Some{C.Id{+index}}:
      {Board.accepted(C.width(key), C.table_for(key, slot), board) == True{} : Bool} &
      {Nat.is_lt(index, Board.count(C.width(key), C.table_for(key, slot))) == True{} : Bool} &
      {C.decode(~key, ~Some{slot}, C.Id{index}) == Some{board} : Maybe<&2, C.Board(key)>}

def Decodes(~key: C.Key, ~slot: C.Selection<key>, +index: Nat, result: Maybe<&2, C.Board(key)>) -> Type:
  match result:
    case None{}:
      {Nat.is_lt(index, Board.count(C.width(key), C.table_for(key, slot))) == False{} : Bool}
    case Some{board}:
      {Nat.is_lt(index, Board.count(C.width(key), C.table_for(key, slot))) == True{} : Bool} &
      {C.encode(~key, ~Some{slot}, board) == Some{C.Id{index}} : Maybe<&2, C.BoardId<key>>}

# Guarantees: a staged codec with certified counts ranks exactly its admitted boards, producing an in-range typed ID that decodes back to the original board.
# Why it matters: the generic bijection applies to the configured API clients actually call.
law codec_catalog_encode_exact:
  for ~key: C.Key
  for ~slot: C.Selection<key>
  for +board: C.Board(key)
  for counted: Rank.Counted(C.width(key), C.table_for(key, slot))
  Encodes(~key, ~slot, board, C.encode(~key, ~Some{slot}, board))

# Guarantees: a staged codec with certified counts decodes exactly its dense ID interval and re-encoding returns the original typed ID.
# Why it matters: decode checks even IDs constructed from unchecked external natural numbers.
law codec_catalog_decode_exact:
  for ~key: C.Key
  for ~slot: C.Selection<key>
  for +index: Nat
  for counted: Rank.Counted(C.width(key), C.table_for(key, slot))
  Decodes(~key, ~slot, index, C.decode(~key, ~Some{slot}, C.Id{index}))
