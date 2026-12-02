import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeDigitNormal.bend as NormalProof
import ./CodecFreeDigitNormalLaws.bend as Normal
import ./CodecFreeNativeDigitsLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call

def transfer(+radix: Normal.Radix,+from: Digits.Number,+to: Digits.Number,
  same: {from == to : Digits.Number},ready: Normal.Ready(radix,to)) -> Normal.Ready(radix,from):
  Normal.Radix{+base,_,_,_} = radix
  (+limbs,valid) = ready
  +before = Digits.valid_through_at(base,limbs,to)
  +after = Digits.valid_through_at(base,limbs,from)
  (limbs,Equal.trans(Bool,after,before,True{},
    Equal.cong(Digits.Number,Bool,n => Digits.valid_through_at(base,limbs,n),from,to,same),valid))

def suffix_of(prefix: Factored.Prefix) -> Nat:
  Factored.TailFactors{_,suffix,_,_,_,_,_,_,_} = prefix
  suffix

def unpack_count(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~lift: Nat -> D,
  +rows: Nat,+modulus: Nat,+suffix: Nat,+cap: Nat,+need: Nat,+ones: U32,+zeros: U32,+common: U32,+occupied: U32,cache: Factors.Cache) ->
  {Call.untracked(~D,~add,~scale,~lift,rows,Factored.TailFactors{modulus,suffix,cap,need,ones,zeros,common,occupied,cache}) ==
    Free.count(~D,~add,~scale,~lift,rows,suffix,modulus,need,ones,zeros,common,occupied) : D}:
  {==}

def facts_normal(+rows: Nat,prefix: Factored.Prefix,
  width: {Nat.is_le(suffix_of(prefix),13n) == True{} : Bool}) ->
  Normal.Ready(Normal.native_radix(),
    Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,prefix)):
  match prefix:
    case Factored.TailFactors{+modulus,+suffix,+cap,+need,+ones,+zeros,+common,+occupied,+cache}:
      +factors : Factored.Prefix = Factored.TailFactors{modulus,suffix,cap,need,ones,zeros,common,occupied,cache}
      transfer(Normal.native_radix(),Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,factors),
        Free.count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,suffix,modulus,need,ones,zeros,common,occupied),
        unpack_count(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,modulus,suffix,cap,need,ones,zeros,common,occupied,cache),
        Normal.codec_free_row_native_normal(rows,suffix,modulus,need,ones,zeros,common,occupied,width))

def from_state(+seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,state: Residual.State,
  +width: {Nat.is_le(suffix,13n) == True{} : Bool}) ->
  Laws.NormalAt(Nat.add(seen,1n+bottom),bottom,suffix,Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +factors = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +actual = Laws.count(rows,bottom,suffix,key,state)
      +dispatched = Sweep.count_prefix(~Digits.Number,~Digits.add,~Digits.scale,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
        rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),factors)
      +untracked = Call.untracked(~Digits.Number,~Digits.add,~Digits.scale_weight,~Digits.from_nat,rows,factors)
      disabled =>
        transfer(Normal.native_radix(),actual,untracked,
          Equal.trans(Digits.Number,actual,dispatched,untracked,
            Call.codec_row_sweep_typed_count_call(~Digits.Number,~Digits.add,~Digits.scale,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
              seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue),
            Call.codec_row_sweep_untracked_prefix_call(~Digits.Number,~Digits.add,~Digits.scale,~Digits.scale_weight,~Digits.is_zero,~Digits.from_nat,
              rows,bottom,current,left,factors,disabled)),facts_normal(rows,factors,width))

def Laws.codec_row_sweep_native_untracked_normal(seen,bottom,suffix,playable,cap,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +key = Live.key(rows,suffix,done,playable,cap)
  +state = Native.reached(key,Live.prefix_bits(rows,seen,done,upper))
  from_state(seen,bottom,suffix,Live.columns(rows,suffix,done),playable,cap,state,
    CallProof.suffix_width(rows,suffix,done,playable,cap,valid))
