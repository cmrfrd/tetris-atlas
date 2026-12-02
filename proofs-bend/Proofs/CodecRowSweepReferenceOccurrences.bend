import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Join
import ../Tetris/CodecResidual.bend as Residual
import ./CodecCapCarrier.bend as CutProof
import ./CodecCapGeometryLaws.bend as Cut
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepCatalogReplay.bend as CatalogProof
import ./CodecRowSweepCatalogReplayLaws.bend as CatalogReplay
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecRowSweepPrefixResidueLaws.bend as Need
import ./CodecRowSweepReferenceOccurrencesLaws.bend as Laws
import ./CodecRowSweepRestoredLaws.bend as Restored
import ./CodecRowSweepSuffixPopulation.bend as SuffixProof
import ./CodecRowSweepSuffixPopulationLaws.bend as Suffix
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepWordPopulationLaws.bend as Population
import ./CodecWordPopulationLaws.bend as Ref

def flag_size(bit: Bool) -> {Free.flag(bit) == Codec.size(bit) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def at_state(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),+prefix: +List<Bool>,
  +lower: Word(open),+rest: Word(Nat.mul(suffix,Nat.add(seen,open))),state: Residual.State,
  replay: CatalogReplay.ExactCatalogGate(Nat.add(seen,open),open,suffix,key,Restored.word(seen,open,suffix,upper,lower,rest),
    Codec.collect(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open))),Ref.seen(Route.grow(prefix,Ref.Root{})),
      Join.join(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest)),state)) ->
  Laws.Occurrence(seen,open,suffix,key,upper,prefix,Join.join(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest),state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,open)
      +tail = Nat.mul(suffix,rows)
      +size = Nat.mul(1n+suffix,rows)
      +remaining = Nat.add(open,tail)
      +quota = Residue.quota(key)
      +factors = Factored.prefix_factors(rows,1n+quota,suffix,open,common,occupied,current,left,residue,Factors.OnDemand{})
      +ctx = Trace.factor_context(quota,factors)
      +want = Need.need(factors)
      +items = Laws.encoded(rows,suffix,quota,factors)
      +unread = Join.join(open,tail,lower,rest)
      +restored = Suffix.restore(seen,open,tail,upper,unread)
      +word = Restored.word(seen,open,suffix,upper,lower,rest)
      +ok = Population.accepted(rows,suffix,ctx,want,word)
      +bits = Codec.collect(remaining,Ref.seen(Route.grow(prefix,Ref.Root{})),unread)
      +retained = Catalog.structural(key,bits)
      +target = Codec.size(retained)
      Equal.trans(Nat,Ref.copies(remaining,unread,Suffix.strip(seen,open,tail,upper,items)),Ref.copies(size,restored,items),target,
        Suffix.codec_row_sweep_suffix_occurrences(seen,open,tail,upper,items,unread),
        Equal.trans(Nat,Ref.copies(size,restored,items),Ref.copies(size,word,items),target,
          Equal.cong(Word(size),Nat,w => Ref.copies(size,w,items),restored,word,
            Suffix.codec_row_sweep_suffix_restore(seen,open,tail,upper,lower,rest)),
          Equal.trans(Nat,Ref.copies(size,word,items),Free.flag(ok),target,
            Population.codec_row_sweep_encoded_occurrences(rows,suffix,ctx,want,word),
            Equal.trans(Nat,Free.flag(ok),Free.flag(retained),target,
              Equal.cong(Bool,Nat,Free.flag,ok,retained,replay),flag_size(retained)))))

def through_cut(+seen: Nat,+open: Nat,+suffix: Nat,+key: Catalog.Key,+upper: Word(seen),+prefix: +List<Bool>,
  +unread: Word(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open)))),+state: Residual.State,
  cut: Cut.Cut<open,Nat.mul(suffix,Nat.add(seen,open))>,
  same: {CutProof.join_cut(open,Nat.mul(suffix,Nat.add(seen,open)),cut) == unread : Word(Nat.add(open,Nat.mul(suffix,Nat.add(seen,open))))},
  next: @+lower: Word(open) -> @+rest: Word(Nat.mul(suffix,Nat.add(seen,open))) ->
    Laws.Occurrence(seen,open,suffix,key,upper,prefix,Join.join(open,Nat.mul(suffix,Nat.add(seen,open)),lower,rest),state)) ->
  Laws.Occurrence(seen,open,suffix,key,upper,prefix,unread,state):
  match cut:
    case Cut.Cut{+lower,+rest}:
      %same : Laws.Occurrence(seen,open,suffix,key,upper,prefix,_,state)
      next(lower,rest)

def Laws.codec_row_sweep_reference_occurrence(seen,bottom,suffix,playable,cap,done,upper,unread,valid):
  +open = {1n+bottom : Nat}
  +rows = Nat.add(seen,open)
  +tail = Nat.mul(suffix,rows)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(key,prefix)
  through_cut(seen,open,suffix,key,upper,prefix,unread,state,Cut.cut_word(open,tail,unread),CutProof.join_restores(open,tail,unread),
    +lower => +rest => at_state(seen,open,suffix,key,upper,prefix,lower,rest,state,
      CatalogReplay.codec_row_sweep_exact_leaf_replay(seen,bottom,suffix,playable,cap,done,upper,lower,rest,valid)))
