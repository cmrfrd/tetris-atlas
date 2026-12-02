import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecWordPopulationLaws.bend as Ref

# 372. Reference occurrences for the live replay's unread suffixes

def encoded(+rows: Nat,+suffix: Nat,+quota: Nat,+factors: Factored.Prefix) -> +List<Word(Nat.mul(1n+suffix,rows))>:
  Population.encoded(rows,suffix,Need.need(factors),Trace.run(rows,suffix,Trace.factor_context(quota,factors),Trace.initial(suffix)))

def Occurrence(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),+prefix: +List<Bool>,
  +unread: Word(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open)))),state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +items = encoded(rows,suffix,quota,factors)
      +bits = Codec.collect(Nat.add(open,tail),Ref.seen(Route.grow(prefix,Ref.Root{})),unread)
      {Ref.copies(Nat.add(open,tail),unread,Suffix.strip(seen,open,tail,upper,items)) == Codec.size(Catalog.structural(key,bits)) : Nat}

# Guarantees: every unread suffix occurs exactly once after stripping the live replay population if the reference catalog leaf accepts it, and zero times otherwise.
# Why it matters: exact suffix multiplicity is independent of sweep order or placement of the partial column boundary.
law codec_row_sweep_reference_occurrence:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +unread: Word(Nat.add(1n+bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom))))
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  Occurrence(seen,1n+bottom,suffix,key,upper,prefix,unread,Native.reached(key,prefix))
