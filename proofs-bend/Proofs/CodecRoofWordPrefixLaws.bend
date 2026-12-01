import Base
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofWordLaws.bend as WordGrid

# 281. Physical masks and the codec's visited prefix

def observe(n: Nat,word: Word(n),prefix: +List<Bool>) -> Bool:
  match n word prefix:
    case 1n+k WCon{cell,tail} Con{bit,rest}: Bool.and(Prefix.agrees(bit,cell),observe(k,tail,rest))
    case _ _ _: True{}

# Guarantees: the native column observations and the top-first word comparison fix exactly the same cells.
# Why it matters: a physical prefix count can be identified with a subtree of the structural rank/select reference.
law codec_roof_grid_word_prefix:
  for +n: Nat
  for +word: Word(Nat.mul(n,20n))
  for +prefix: +List<Bool>
  {Prefix.observed(n,prefix,Grid.native_columns(n,20n,WordGrid.decode(n,word))) ==
    observe(Nat.mul(n,20n),word,prefix) : Bool}
