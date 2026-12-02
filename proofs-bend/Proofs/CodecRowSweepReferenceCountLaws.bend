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
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Occurs
import ./CodecWordPopulationLaws.bend as Ref

# 374. Exact reference subtree count of the live replay population

def CountAt(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+prefix: +List<Bool>,state: Residual.State) -> Data:
  match state:
    case Residual.Rejected{}: Unit
    case Residual.Live{common,occupied,current,left,residue}:
      +rows = Nat.add(seen,open)
      +remaining = Nat.add(open,Nat.mul(suffix,rows))
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +saved = Ref.seen(Route.grow(prefix,Ref.Root{}))
      {List.length(&2,Word(Nat.mul(1n+suffix,rows)),Occurs.encoded(rows,suffix,quota,factors)) ==
        Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,saved)) : Nat}

# Guarantees: the actual live replay word population has the exact reference catalog subtree count for the typed prefix.
# Why it matters: structural count equivalence can now use total replay mass, including every retained word exactly once.
law codec_row_sweep_reference_replay_count:
  for +seen: Nat
  for +bottom: Nat
  for +suffix: Nat
  for +playable: Nat
  for +cap: Nat
  for +done: +List<Word(Nat.add(seen,1n+bottom))>
  for +upper: Word(seen)
  for +valid: {Catalog.valid(Live.key(Nat.add(seen,1n+bottom),suffix,done,playable,cap)) == True{} : Bool}
  -rows = Nat.add(seen,1n+bottom)
  -key = Live.key(rows,suffix,done,playable,cap)
  -prefix = Live.prefix_bits(rows,seen,done,upper)
  CountAt(seen,1n+bottom,suffix,key,prefix,Native.reached(key,prefix))
