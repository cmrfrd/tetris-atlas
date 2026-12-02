import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofByteOrderLaws.bend as Byte
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeWordsLaws.bend as Range
import ./CodecRoofStructuralCapacityLaws.bend as Population
import ./CodecRoofSubtreeLaws.bend as Subtree
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 454. Exact physical roof range mass in the reference rank walk

def physical_test(+column: Nat,+bound: Word(8n),board: Grid.Grid(10n,20n)) -> Bool:
  Range.admits(column,Byte.value(8n,bound),Upper.shifted_layout(12n,Grid.native_columns(10n,20n,board)))

def count_layouts(+column: Nat,+bound: Word(8n),boards: +List<Grid.Grid(10n,20n)>) -> Nat:
  match boards:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Codec.size(physical_test(column,bound,head)),count_layouts(column,bound,tail))

def count(+column: Nat,+bound: Word(8n),query: Population.Query) -> Nat:
  count_layouts(column,bound,Population.grids(query))

def skipped(+left: Nat,+route: Words.Route,+cap: Nat,+bound: Word(8n)) -> Nat:
  Rank.before(~Nat,~(cap => bits => Subtree.removed(cap,bits)),left,8n,cap,Words.seen(route),bound)

# Guarantees: at an aligned full-height prefix, counting physical roof boards whose selected byte precedes the bound gives the exact skipped mass in the ordinary reference rank walk.
# Why it matters: each skipped reference subtree is charged once, with the same full-board hole budget and original board bits.
law codec_roof_range_word_mass:
  for +left: Nat
  for +route: Words.Route
  for +cap: Nat
  for +column: Nat
  for +bound: Word(8n)
  for +at: {Words.full_size(route,8n+left) == 200n : Nat}
  for +aligned: {Nat.mul(column,20n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}
  {count(column,bound,Population.Query{Interval.forward(route,[]),cap}) == skipped(left,route,cap,bound) : Nat}
