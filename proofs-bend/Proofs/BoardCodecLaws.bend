import Base
import ../Tetris/BoardCodec.bend as Codec

# 20. Dense board codec

def Counted(+length: Nat, table: Codec.Table<length>) -> Data:
  match length table:
    case 0n Codec.Table{total, bit}: {total == Codec.size(bit) : Nat}
    case 1n+n Codec.Table{total, Codec.Fork{+zero, +one}}:
      Sigma<&2, &2, {total == Nat.add(Codec.count(n, zero), Codec.count(n, one)) : Nat},
        _ => Sigma<&2, &2, Counted(n, zero), _ => Counted(n, one)>>

def Encoding(+length: Nat, +table: Codec.Table<length>, +board: Word(length), result: Maybe<&2, Nat>) -> Type:
  match result:
    case None{}: {Codec.accepted(length, table, board) == False{} : Bool}
    case Some{+id}:
      {Codec.accepted(length, table, board) == True{} : Bool} &
      {Nat.is_lt(id, Codec.count(length, table)) == True{} : Bool} &
      {Codec.select(length, table, id) == Some{board} : Maybe<&2, Word(length)>}

def Decoding(+length: Nat, +table: Codec.Table<length>, +id: Nat, result: Maybe<&2, Word(length)>) -> Type:
  match result:
    case None{}: {Nat.is_lt(id, Codec.count(length, table)) == False{} : Bool}
    case Some{board}:
      {Nat.is_lt(id, Codec.count(length, table)) == True{} : Bool} &
      {Codec.rank(length, table, board) == Some{id} : Maybe<&2, Nat>}

# Guarantees: every table built from a pure rule has exact leaf and subtree completion counts.
# Why it matters: memoized branch weights cannot create holes or aliases in the identifier interval.
law board_codec_build_counted:
  for ~D: Data
  for ~rule: D -> +List<Bool> -> Bool
  for +length: Nat
  for +context: D
  for +prefix: +List<Bool>
  Counted(length, Codec.build(~D, ~rule, length, context, prefix))

# Guarantees: a counted binary table has at most one entry per remaining bit word.
# Why it matters: any exact native prefix weight is bounded by the size of its binary suffix domain.
law board_codec_count_fits_words:
  for +length: Nat
  for +table: Codec.Table<length>
  for counted: Counted(length,table)
  {Nat.is_le(Codec.count(length,table),Nat.pow(2n,length)) == True{} : Bool}

# Guarantees: the built table accepts a bit word exactly when the independent rule accepts the completed reversed prefix.
# Why it matters: the encoding domain is fixed by the source rule rather than by rank and select agreeing with themselves.
law board_codec_build_domain:
  for ~D: Data
  for ~rule: D -> +List<Bool> -> Bool
  for +length: Nat
  for +context: D
  for +prefix: +List<Bool>
  for +board: Word(length)
  {Codec.accepted(length, Codec.build(~D, ~rule, length, context, prefix), board) ==
    rule(context, Codec.collect(length, prefix, board)) : Bool}

# Guarantees: ranking a counted table rejects exactly its nonmembers, and each returned ID is in range and decodes to the same board.
# Why it matters: the codec loses no admitted board cells and assigns no ID to outsiders.
law board_codec_rank_exact:
  for +length: Nat
  for +table: Codec.Table<length>
  for +board: Word(length)
  for checked: Counted(length, table)
  Encoding(length, table, board, Codec.rank(length, table, board))

# Guarantees: selection in a counted table rejects exactly out-of-range IDs, and every decoded board ranks back to that ID.
# Why it matters: the interval is dense and contains no aliases.
law board_codec_select_exact:
  for +length: Nat
  for +table: Codec.Table<length>
  for +id: Nat
  for checked: Counted(length, table)
  Decoding(length, table, id, Codec.select(length, table, id))
