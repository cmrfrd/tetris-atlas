import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecWordPopulationLaws.bend as Words

# 445. Earlier upper prefixes in physical word populations

def admitted(+left: Nat,+width: Nat,+bound: Word(width),word: Word(Nat.add(width,left))) -> Nat:
  Codec.size(Cmp.is_lt(Rank.compare(width,Grid.fit(width,Nat.add(width,left),word),bound)))

def before(+left: Nat,+width: Nat,+bound: Word(width),items: +List<Word(Nat.add(width,left))>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{word,tail}: Nat.add(admitted(left,width,bound,word),before(left,width,bound,tail))

# Guarantees: when the cutoff starts with zero, only words in that branch can be earlier.
# Why it matters: the strict range visits the same zero child as lexical rank.
law codec_roof_prefix_mass_zero:
  for +left: Nat
  for +width: Nat
  for +bound: Word(width)
  for +items: +List<Word(1n+Nat.add(width,left))>
  {before(left,1n+width,WCon{False{},bound},items) ==
    before(left,width,bound,Words.drop_head(Nat.add(width,left),False{},items)) : Nat}

# Guarantees: when the cutoff starts with one, all zero words and the earlier suffixes of one words contribute.
# Why it matters: a range scan and a binary walk assign the same exact weight to each skipped subpopulation.
law codec_roof_prefix_mass_one:
  for +left: Nat
  for +width: Nat
  for +bound: Word(width)
  for +items: +List<Word(1n+Nat.add(width,left))>
  {before(left,1n+width,WCon{True{},bound},items) ==
    Nat.add(List.length(&2,Word(Nat.add(width,left)),Words.drop_head(Nat.add(width,left),False{},items)),
      before(left,width,bound,Words.drop_head(Nat.add(width,left),True{},items))) : Nat}

# Guarantees: the strict prefix test counts exactly the union of preceding subtrees for any exact word population.
# Why it matters: after identifying the physical range population, its count supplies the skipped mass used by rank.
law codec_roof_prefix_mass_exact:
  for ~D: Data
  for ~total: Nat
  for ~rule: D -> +List<Bool> -> Bool
  for ~boards: Words.Boards(~D)
  for ~known: Words.Known(~D,~total,~Words.read_word(~D,~rule),~boards)
  for +left: Nat
  for +width: Nat
  for +route: Words.Route
  for +context: D
  for +bound: Word(width)
  for +fits: {Words.full_size(route,Nat.add(width,left)) == total : Nat}
  -population = Words.follow(route,Nat.add(width,left),boards(Words.full_size(route,Nat.add(width,left)),context))
  {before(left,width,bound,population) == Rank.before(~D,~rule,left,width,context,Words.seen(route),bound) : Nat}
