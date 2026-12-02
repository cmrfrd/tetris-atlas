import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulationLaws.bend as Words

# 285. Support and rule agreement within a prefix

def PrefixOf(~D: Data) -> Type:
  @+context: D -> +List<Bool>

def Support(~D: Data,~width: Nat,~boards: Words.Boards(~D),~prefix: PrefixOf(~D)) -> Type:
  @+size: Nat -> @+data: D -> @+word: Word(size) -> @_: {size == width : Nat} ->
    @_: {Nat.is_lt(0n,Words.copies(size,word,boards(size,data))) == True{} : Bool} ->
    {Prefix.observe(size,word,prefix(data)) == True{} : Bool}

def AgreesOn(~D: Data,~E: Data,~map: D -> E,~width: Nat,~prefix: PrefixOf(~D),~a: Words.BoardTest(~D),~b: Words.BoardTest(~E)) -> Type:
  @+full: Nat -> @+context: D -> @+word: Word(full) -> @_: {full == width : Nat} ->
    @_: {Prefix.observe(full,word,prefix(context)) == True{} : Bool} -> {a(full,context,word) == b(full,map(context),word) : Bool}

# Guarantees: if every word occurring in a population observes a prefix, the entire population can be restricted to that prefix without losing a word.
# Why it matters: pointwise occurrence laws can supply the interval population's prefix premise.
law codec_roof_population_observes_prefix:
  for ~D: Data
  for ~width: Nat
  for ~boards: Words.Boards(~D)
  for ~prefix: PrefixOf(~D)
  for ~support: Support(~D,~width,~boards,~prefix)
  for +route: Words.Route
  for +left: Nat
  for +data: D
  for at: {Words.full_size(route,left) == width : Nat}
  for same: {prefix(data) == Interval.forward(route,[]) : +List<Bool>}
  Interval.AllObserved(route,left,boards(Words.full_size(route,left),data))

# Guarantees: rules that agree on all completed words observing the selected prefix count the same subtree.
# Why it matters: an explicit test of fixed prefix bits can be removed from the leaves of that subtree.
law codec_roof_prefix_rules_count_same:
  for ~D: Data
  for ~E: Data
  for ~map: D -> E
  for ~width: Nat
  for ~prefix: PrefixOf(~D)
  for ~a: D -> +List<Bool> -> Bool
  for ~b: E -> +List<Bool> -> Bool
  for ~agrees: AgreesOn(~D,~E,~map,~width,~prefix,~Words.read_word(~D,~a),~Words.read_word(~E,~b))
  for +left: Nat
  for +route: Words.Route
  for +context: D
  for at: {Words.full_size(route,left) == width : Nat}
  for same: {prefix(context) == Interval.forward(route,[]) : +List<Bool>}
  {Codec.count(left,Codec.build(~D,~a,left,context,Words.seen(route))) ==
    Codec.count(left,Codec.build(~E,~b,left,map(context),Words.seen(route))) : Nat}

# Guarantees: rules that agree on all words observing a selected prefix give identical counted decision trees for its remaining bits.
# Why it matters: the whole subtree can be shared by rank and select after eliminating its redundant prefix test.
law codec_roof_prefix_rules_tree_same:
  for ~D: Data
  for ~E: Data
  for ~map: D -> E
  for ~width: Nat
  for ~prefix: PrefixOf(~D)
  for ~a: D -> +List<Bool> -> Bool
  for ~b: E -> +List<Bool> -> Bool
  for ~agrees: AgreesOn(~D,~E,~map,~width,~prefix,~Words.read_word(~D,~a),~Words.read_word(~E,~b))
  for +left: Nat
  for +route: Words.Route
  for +context: D
  for at: {Words.full_size(route,left) == width : Nat}
  for same: {prefix(context) == Interval.forward(route,[]) : +List<Bool>}
  {Codec.build(~D,~a,left,context,Words.seen(route)) ==
    Codec.build(~E,~b,left,map(context),Words.seen(route)) : Codec.Table<left>}
