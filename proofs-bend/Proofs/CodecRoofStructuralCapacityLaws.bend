import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecRoof.bend as Roof
import ./CodecDifferenceLaws.bend as Difference
import ./CodecRoofCanonicalPopulationLaws.bend as Canonical
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofGridPopulationLaws.bend as Population
import ./CodecRoofPlayableGridLaws.bend as Playable
import ./CodecRoofWordPrefixLaws.bend as WordPrefix
import ./CodecRoofWordLaws.bend as WordGrid

# 284. Structural capacity of a physical roof prefix

type Query is Data:
  Query{prefix: +List<Bool>,cap: Nat}

def key(cap: Nat) -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n,20n},20n,cap}

def word(bits: +List<Bool>) -> Word(200n):
  WordGrid.from_collected(200n,bits)

def grid(bits: +List<Bool>) -> Grid.Grid(10n,20n):
  WordGrid.decode(10n,word(bits))

def roof(board: Grid.Grid(10n,20n)) -> Bool:
  Roof.excluded(Playable.game(board))

def tall(board: Grid.Grid(10n,20n)) -> Bool:
  Canonical.tall(Grid.native_columns(10n,20n,board))

def admitted(query: Query,+bits: +List<Bool>) -> Bool:
  Query{prefix,cap} = query
  Bool.and(WordPrefix.observe(200n,word(bits),prefix),Catalog.structural(key(cap),bits))

def excluded(query: Query,bits: +List<Bool>) -> Bool:
  +board = grid(bits)
  Bool.and(tall(board),roof(board))

def removed(+query: Query,+bits: +List<Bool>) -> Bool:
  Bool.and(admitted(query,bits),excluded(query,bits))

def grids(query: Query) -> +List<Grid.Grid(10n,20n)>:
  Query{prefix,cap} = query
  Population.population(prefix,12n,cap)

def cardinality(query: Query) -> Nat:
  List.length(&2,Grid.Grid(10n,20n),grids(query))

def removed_mass(+n: Nat,+query: Query) -> Nat:
  Codec.count(n,Codec.build(~Query,~(q => bits => removed(q,bits)),n,query,[]))

def structural_capacity(+n: Nat,+query: Query) -> Nat:
  Codec.count(n,Codec.build(~Query,~(q => bits => admitted(q,bits)),n,query,[]))

def retained_mass(+n: Nat,+query: Query) -> Nat:
  Difference.kept(~Query,~(q => bits => admitted(q,bits)),~excluded,n,query,[])

# Guarantees: the explicit physical roof count agrees with the reference count of structural words observing the prefix and admitting the roof exclusion.
# Why it matters: summing the exact physical occurrences gives the excluded interval weight with each board counted once.
law codec_roof_structural_prefix_removed_exact:
  for +n: Nat
  for +query: Query
  for full: {n == 200n : Nat}
  {cardinality(query) == removed_mass(n,query) : Nat}

# Guarantees: the structural count restricted to the observed prefix splits exactly into removed and retained boards.
# Why it matters: exact subtraction at a prefix leaves the full count of retained completions.
law codec_roof_structural_prefix_partition:
  for +n: Nat
  for +query: Query
  for full: {n == 200n : Nat}
  {structural_capacity(n,query) == Nat.add(cardinality(query),retained_mass(n,query)) : Nat}

# Guarantees: every physical roof prefix count fits the corresponding structural prefix capacity.
# Why it matters: its canonical weight can be subtracted with no arithmetic underflow.
law codec_roof_structural_prefix_bound:
  for +n: Nat
  for +query: Query
  for full: {n == 200n : Nat}
  {Nat.is_le(cardinality(query),structural_capacity(n,query)) == True{} : Bool}
