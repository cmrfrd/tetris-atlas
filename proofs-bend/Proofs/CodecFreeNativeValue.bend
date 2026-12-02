import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeCount.bend as CountProof
import ./CodecFreeCountLaws.bend as Count
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeDigitValue.bend as ValueProof
import ./CodecFreeDigitValueLaws.bend as Value
import ./CodecFreeNativeDigits.bend as NativeDigits
import ./CodecFreeNativeDigitsLaws.bend as DigitCount
import ./CodecFreeNativeValueLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecWordPopulationLaws.bend as Words

def facts_value(+rows: Nat,prefix: Factored.Prefix) ->
  {Value.value(Normal.native_radix(),Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,prefix)) ==
    Call.untracked(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,prefix) : Nat}:
  match prefix:
    case Factored.TailFactors{+modulus,+suffix,+cap,+need,+ones,+zeros,+common,+occupied,+cache}:
      +factors : Factored.Prefix = Factored.TailFactors{modulus,suffix,cap,need,ones,zeros,common,occupied,cache}
      +wide = Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,factors)
      +free = Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied)
      +scalar = Call.untracked(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,factors)
      +reference = Free.count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,suffix,modulus,need,ones,zeros,common,occupied)
      Equal.trans(Nat,Value.value(Normal.native_radix(),wide),Value.value(Normal.native_radix(),free),scalar,
        Equal.cong(Digits.Number,Nat,n => Value.value(Normal.native_radix(),n),wide,free,
          NativeDigits.unpack_count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,modulus,suffix,cap,need,ones,zeros,common,occupied,cache)),
        Equal.trans(Nat,Value.value(Normal.native_radix(),free),reference,scalar,Value.codec_free_row_native_value(rows,suffix,modulus,need,ones,zeros,common,occupied),
          Equal.sym(Nat,scalar,reference,
            NativeDigits.unpack_count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,modulus,suffix,cap,need,ones,zeros,common,occupied,cache))))

def from_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,+prefix: +List<Bool>,state: Residual.State,
  scalar_count: Count.NativeAt(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,~Sweep.scalar,
    seen,bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,state)) ->
  Laws.ValueAt(seen,bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},prefix,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +remaining = Call.remaining(rows,bottom,suffix)
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +actual = DigitCount.count(rows,bottom,suffix,key,state)
      +wide = Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,factors)
      +plain = Call.untracked(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,factors)
      +scalar = Sweep.count_with(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,
        Residual.rules(key),remaining,state)
      +target = Codec.count(remaining,Codec.build(~Catalog.Key,~Catalog.structural,remaining,key,Words.seen(Route.grow(prefix,Words.Root{}))))
      +disabled =>
        Equal.trans(Nat,Value.value(Normal.native_radix(),actual),Value.value(Normal.native_radix(),wide),target,
          Equal.cong(Digits.Number,Nat,n => Value.value(Normal.native_radix(),n),actual,wide,
            Call.codec_row_sweep_untracked_live_call(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
              seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue,disabled)),
          Equal.trans(Nat,Value.value(Normal.native_radix(),wide),plain,target,facts_value(rows,factors),
            Equal.trans(Nat,plain,scalar,target,Equal.sym(Nat,scalar,plain,
              Call.codec_row_sweep_untracked_live_call(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,
                seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue,disabled)),scalar_count(disabled))))

def Laws.codec_row_sweep_native_untracked_catalog_value(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +prefix = Live.prefix_bits(rows,seen,done,upper)
  from_state(seen,bottom,suffix,Live.columns(rows,suffix,done),playable,cap,prefix,Native.reached(key,prefix),
    Count.codec_row_sweep_scalar_untracked_catalog_count(seen,bottom,suffix,playable,cap,done,upper,valid))
