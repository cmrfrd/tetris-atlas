import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ../Tetris/CodecFactored.bend as Factored
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFreeArithmeticLaws.bend as Arithmetic
import ./CodecFreeHistory.bend as HistoryProof
import ./CodecFreeHistoryLaws.bend as History
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepGroupsLaws.bend as Groups
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepNativeCall.bend as CallProof
import ./CodecRowSweepNativeCallLaws.bend as Call
import ./CodecRowSweepNativeFreeLaws.bend as Laws
import ./CodecRowSweepTrackedArithmetic.bend as Scalars
import ./CodecRowSweepTransferLaws.bend as Credit

def untracked_rows(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,
  ~mass: D -> Nat,~sum: Credit.Additive(~D,~add,~mass),~scaled: Groups.Scaled(~D,~free_scale,~mass),
  ~lift_ok: @+n: Nat -> {mass(lift(n)) == n : Nat},
  +rows: Nat,+radix: Residue.Radix,+bottom: Nat,+current: U32,+left: U32,+n: Nat,+cap: Nat,+need: Nat,
  +ones: U32,+zeros: U32,+common: U32,+occupied: U32,+cache: Factors.Cache,
  disabled: {Call.tracks(rows,bottom,current,left,Factored.TailFactors{1n+Residue.quota(radix),n,cap,need,ones,zeros,common,occupied,cache}) ==
    False{} : Bool}) ->
  {mass(Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),
      Factored.TailFactors{1n+Residue.quota(radix),n,cap,need,ones,zeros,common,occupied,cache})) ==
    History.size(n,Laws.histories(rows,n,radix,Factored.TailFactors{1n+Residue.quota(radix),n,cap,need,ones,zeros,common,occupied,cache})) : Nat}:
  +mod = {1n+Residue.quota(radix) : Nat}
  +prefix : Factored.Prefix = Factored.TailFactors{mod,n,cap,need,ones,zeros,common,occupied,cache}
  +actual = Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),prefix)
  +free = Free.count(~D,~add,~free_scale,~lift,rows,n,mod,need,ones,zeros,common,occupied)
  +scalar = Free.count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar,rows,n,mod,need,ones,zeros,common,occupied)
  +tally = History.size(n,Laws.histories(rows,n,radix,prefix))
  Equal.trans(Nat,mass(actual),mass(free),tally,
    Equal.cong(Bool,Nat,track => mass(Sweep.count_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,track,
        rows,Sweep.Limits{n,cap,mod},need,ones,zeros,common,occupied)),Call.tracks(rows,bottom,current,left,prefix),False{},disabled),
    Equal.trans(Nat,mass(free),scalar,tally,
      Arithmetic.codec_free_row_count_arithmetic_exact(~D,~add,~free_scale,~lift,~mass,~sum,~scaled,~lift_ok,rows,n,mod,need,ones,zeros,common,occupied),
      History.codec_free_history_count(n,rows,radix,need,ones,zeros,common,occupied)))

def from_state(~D: Data,~add: D -> D -> D,~scale: Nat -> D -> D,~free_scale: Nat -> D -> D,~is_zero: D -> Bool,~lift: Nat -> D,
  ~mass: D -> Nat,~sum: Credit.Additive(~D,~add,~mass),~scaled: Groups.Scaled(~D,~free_scale,~mass),
  ~lift_ok: @+n: Nat -> {mass(lift(n)) == n : Nat},
  +seen: Nat,+bottom: Nat,+suffix: Nat,+columns: Nat,+playable: Nat,+cap: Nat,state: Residual.State) ->
  Laws.CountAt(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,Nat.add(seen,1n+bottom),bottom,suffix,
    Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      +rows = Nat.add(seen,1n+bottom)
      +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
      +state : Residual.State = Residual.Live{common,occupied,current,left,residue}
      +prefix = Call.factors(rows,bottom,suffix,key,common,occupied,current,left,residue)
      +radix = Residue.select(Residue.catalog_remainder(key))
      +mod = {1n+Residue.quota(radix) : Nat}
      +budget = Nat.add(U32.to_nat(left),Nat.sub(Game.height(current),Cells.column_count(current)))
      +need = Nat.mod(Nat.sub(Nat.add(Cells.column_count(current),mod),U32.to_nat(residue)),mod)
      +ones = U32.shln(current,1n+bottom)
      +zeros = U32.and(U32.xor(Factors.window(rows),Factors.window(1n+bottom)),U32.not(ones))
      +actual = Sweep.count_with(~D,~add,~scale,~free_scale,~is_zero,~lift,Residual.rules(key),Call.remaining(rows,bottom,suffix),state)
      +count = Sweep.count_prefix(~D,~add,~scale,~free_scale,~is_zero,~lift,rows,1n+bottom,U32.is_ne(current,0),U32.to_nat(left),prefix)
      disabled =>
        Equal.trans(Nat,mass(actual),mass(count),History.size(suffix,Laws.histories(rows,suffix,radix,prefix)),
          Equal.cong(D,Nat,mass,actual,count,Call.codec_row_sweep_typed_count_call(~D,~add,~scale,~free_scale,~is_zero,~lift,
            seen,bottom,suffix,columns,playable,cap,common,occupied,current,left,residue)),
          untracked_rows(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,~sum,~scaled,~lift_ok,rows,radix,bottom,current,left,
            suffix,budget,need,ones,zeros,common,occupied,Factors.OnDemand{},disabled))

def Laws.codec_row_sweep_untracked_history_count(D,add,scale,free_scale,is_zero,lift,mass,sum,scaled,lift_ok,seen,bottom,suffix,playable,cap,done,upper):
  +rows = Nat.add(seen,1n+bottom)
  +width = Live.columns(rows,suffix,done)
  +key = Live.key(rows,suffix,done,playable,cap)
  from_state(~D,~add,~scale,~free_scale,~is_zero,~lift,~mass,~sum,~scaled,~lift_ok,seen,bottom,suffix,width,playable,cap,
    Residue.reached(key,Live.prefix_bits(rows,seen,done,upper)))

def scalar_lift(+n: Nat) -> {Sweep.scalar(Sweep.scalar(n)) == n : Nat}:
  {==}

def Laws.codec_row_sweep_untracked_scalar_histories(seen,bottom,suffix,playable,cap,done,upper):
  Laws.codec_row_sweep_untracked_history_count(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,~Sweep.scalar_scale,~Sweep.scalar_zero,~Sweep.scalar,
    ~Sweep.scalar,~Scalars.scalar_add,~Scalars.scalar_scale,~scalar_lift,seen,bottom,suffix,playable,cap,done,upper)
