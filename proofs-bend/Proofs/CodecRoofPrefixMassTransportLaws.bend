import Base
import ../Tetris/BoardCodec.bend as Codec
import ./CodecRoofPrefixMassLaws.bend as Mass
import ./CodecRoofRangeAlignedLaws.bend as Aligned
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 452. Preserve a strict cutoff when stripping a known prefix

def count(+size: Nat,+offset: Nat,+bound: Word(8n),items: +List<Word(size)>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Codec.size(Aligned.after(size,offset,bound,head)),count(size,offset,bound,tail))

# Guarantees: when each full word observes a column-aligned prefix, stripping that prefix preserves the strict range count.
# Why it matters: a physical count uses whole boards, while the rank walk compares only the unread bits at the prefix boundary.
law codec_roof_prefix_mass_transport:
  for +route: Words.Route
  for +left: Nat
  for +offset: Nat
  for +bound: Word(8n)
  for +items: +List<Word(Words.full_size(route,8n+left))>
  for +aligned: {offset == Aligned.bits(route,0n) : Nat}
  for observed: Interval.AllObserved(route,8n+left,items)
  {count(Words.full_size(route,8n+left),offset,bound,items) ==
    Mass.before(left,8n,bound,Words.follow(route,8n+left,items)) : Nat}
