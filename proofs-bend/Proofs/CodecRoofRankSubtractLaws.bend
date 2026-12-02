import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecRoofColumnRankLaws.bend as Block

# 456. Correct an admitted board's structural rank by its earlier exclusions

def retained_rank(accepted: Bool,rank: Maybe<&2,Nat>,earlier: Nat) -> Maybe<&2,Nat>:
  match accepted rank:
    case True{} Some{id}: Some{Nat.sub(id,earlier)}
    case _ _: None{}

# Guarantees: when the target is retained, subtracting the earlier removed words from its structural rank gives its exact retained rank, and a rejected target receives no ID.
# Why it matters: the encoder can use the fast structural rank and add only the excluded mass over disjoint skipped blocks.
law codec_roof_rank_subtract_earlier:
  for ~D: Data
  for ~base: D -> +List<Bool> -> Bool
  for ~exclude: D -> +List<Bool> -> Bool
  for +width: Nat
  for +context: D
  for +visited: +List<Bool>
  for +word: Word(width)
  -bits = Codec.collect(width,visited,word)
  -base_table = Codec.build(~D,~base,width,context,visited)
  -removed_table = Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),exclude(d,raw))),width,context,visited)
  -retained_table = Codec.build(~D,~(+d => +raw => Bool.and(base(d,raw),Bool.not(exclude(d,raw)))),width,context,visited)
  {retained_rank(Bool.and(base(context,bits),Bool.not(exclude(context,bits))),
      Codec.rank(width,base_table,word),Block.before_word(width,removed_table,word)) ==
    Codec.rank(width,retained_table,word) : Maybe<&2,Nat>}
