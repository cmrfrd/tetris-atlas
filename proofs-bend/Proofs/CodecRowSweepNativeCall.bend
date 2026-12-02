import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecPrefixCharge.bend as SplitProof
import ./CodecPrefixChargeLaws.bend as Split
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepLiveResidue.bend as ResidueProof
import ./CodecRowSweepLiveResidueLaws.bend as Residue
import ./CodecResidualResidueLaws.bend as Native
import ./CodecWide.bend as Div
import ./CodecRowSweepNativeCallLaws.bend as Laws

def split_at(+quota: Nat,+bottom: Nat,+suffix: Nat,fits: {Nat.is_le(bottom,quota) == True{} : Bool}) ->
  {Residual.split_remaining(1n+quota,Nat.add(bottom,Nat.mul(suffix,1n+quota))) == (suffix,bottom) : Nat & Nat}:
  +rest = Nat.mul(suffix,1n+quota)
  Equal.trans(Nat & Nat,Residual.split_remaining(1n+quota,Nat.add(bottom,rest)),Residual.split_remaining(1n+quota,Nat.add(rest,bottom)),
    (suffix,bottom),Equal.cong(Nat,Nat & Nat,Residual.split_remaining(1n+quota),Nat.add(bottom,rest),Nat.add(rest,bottom),A.add_comm(bottom,rest)),
    Split.codec_residual_split_remaining_exact(quota,suffix,bottom,fits))

def typed_split(+seen: Nat,+bottom: Nat,+suffix: Nat) ->
  {Residual.split_remaining(Nat.add(seen,1n+bottom),Nat.add(bottom,Nat.mul(suffix,Nat.add(seen,1n+bottom)))) == (suffix,bottom) : Nat & Nat}:
  +rows = Nat.add(seen,1n+bottom)
  +quota = Nat.add(seen,bottom)
  +order = A.add_comm(bottom,seen)
  +fits : {Nat.is_le(bottom,quota) == True{} : Bool} =
    (%order : {Nat.is_le(bottom,_) == True{} : Bool} Div.le_append(bottom,seen))
  %Equal.sym(Nat,rows,1n+quota,A.add_succ(seen,bottom)) :
    {Residual.split_remaining(_,Nat.add(bottom,Nat.mul(suffix,_))) == (suffix,bottom) : Nat & Nat}
  split_at(quota,bottom,suffix,fits)

def modulus(remainder: Nat) ->
  {U32.to_nat(U32.from_nat(Catalog.cell_modulus(remainder))) == 1n+Native.quota(Native.select(remainder)) : Nat}:
  match remainder:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n+k: {==}

def Laws.codec_row_sweep_typed_count_call(D,add,scale,free_scale,is_zero,lift,seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue):
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +mod = U32.from_nat(Catalog.cell_modulus(Nat.mod(columns,4n)))
  +left_after = Nat.add(bottom,Nat.mul(suffix,rows))
  raw = Residual.split_remaining(rows,left_after)
  +want = Laws.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
  +result = Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),want)
  Equal.trans(D,Sweep.live_count(~D,~add,~scale,~free_scale,~is_zero,~lift,raw,Residual.Rules{rows,mod},common,occupied,current,left,residue),
    Sweep.live_count(~D,~add,~scale,~free_scale,~is_zero,~lift,(suffix,bottom),Residual.Rules{rows,mod},common,occupied,current,left,residue),result,
    Equal.cong(Nat & Nat,D,pair => Sweep.live_count(~D,~add,~scale,~free_scale,~is_zero,~lift,pair,Residual.Rules{rows,mod},common,occupied,current,left,residue),
      raw,(suffix,bottom),typed_split(seen,bottom,suffix)),
    Equal.cong(Nat,D,m => Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),
        Factored.prefix_factors(rows,m,suffix,1n+bottom,common,occupied,current,left,residue,Factors.OnDemand{})),
      U32.to_nat(mod),1n+Residue.quota(key),modulus(Nat.mod(columns,4n))))

def suffix_width(+rows: Nat,+suffix: Nat,+done: +List<Word(rows)>,+playable: Nat,+cap: Nat,
  valid: {Catalog.valid(Live.key(rows,suffix,done,playable,cap)) == True{} : Bool}) ->
  {Nat.is_le(suffix,13n) == True{} : Bool}:
  +count = List.length(&2,Word(rows),done)
  +width = Live.columns(rows,suffix,done)
  +part = Nat.add(1n+suffix,count)
  +width_ok = SplitProof.catalog_columns_fit(width,playable,rows,cap,valid)
  A.le_trans(1n+suffix,part,14n,Div.le_append(1n+suffix,count),A.le_left(width,part,14n,A.add_comm(count,1n+suffix),width_ok))

def Laws.codec_row_sweep_untracked_prefix_call(D,add,scale,free_scale,is_zero,lift,rows,bottom,current,left,prefix,disabled):
  match prefix:
    case Factored.TailFactors{+modulus,+suffix,+cap,+need,+ones,+zeros,+common,+occupied,cache}:
      +p : Factored.Prefix = Factored.TailFactors{modulus,suffix,cap,need,ones,zeros,common,occupied,cache}
      Equal.cong(Bool,D,track => Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,track,
        rows,Sweep.Limits{suffix,cap,modulus},need,ones,zeros,common,occupied),Laws.tracks(rows,bottom,current,left,p),False{},disabled)

def Laws.codec_row_sweep_untracked_live_call(D,add,scale,free_scale,is_zero,lift,seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue,disabled):
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
  +prefix = Laws.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
  +actual = Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),Laws.remaining(rows,bottom,suffix),state)
  +dispatched = Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),prefix)
  +expected = Laws.untracked(~D,~add,~free_scale,~lift,rows,prefix)
  Equal.trans(D,actual,dispatched,expected,
    Laws.codec_row_sweep_typed_count_call(~D,~add,~scale,~free_scale,~is_zero,~lift,
      seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue),
    Laws.codec_row_sweep_untracked_prefix_call(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,bottom,current,left,prefix,disabled))
