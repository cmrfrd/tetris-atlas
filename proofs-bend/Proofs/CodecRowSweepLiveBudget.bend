import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./CodecPrefixChargeLaws.bend as Charge
import ./CodecResidualBudget.bend as BudgetProof
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualNatural.bend as Natural
import ./CodecResidualResidueLaws.bend as Native
import ./CodecRowSweepLiveBudgetLaws.bend as Laws
import ./CodecRowSweepLiveColumns.bend as LiveProof
import ./CodecRowSweepLiveColumnsLaws.bend as Live
import ./CodecRowSweepPhysical.bend as Physical
import ./Equality.bend as E

def prefix_holes(+seen: Nat,+bottom: Nat,+suffix: Nat,done: +List<Word(Nat.add(seen,1n+bottom))>,+upper: Word(seen)) ->
  {Budget.prefix_holes(Live.columns(Nat.add(seen,1n+bottom),suffix,done),Nat.add(seen,1n+bottom),
    Live.prefix_bits(Nat.add(seen,1n+bottom),seen,done,upper)) ==
    Nat.add(Laws.closed_holes(Nat.add(seen,1n+bottom),done),Charge.prefix_debit(seen,False{},upper)) : Nat}:
  match done:
    case Nil{}:
      +height = Nat.add(seen,1n+bottom)
      +actual = Columns.take(height,Columns.bits(seen,upper))
      +expected : Columns.Cut<height> = Columns.Partial{seen,bottom,upper,{==}}
      Equal.cong(Columns.Cut<height>,Nat,cut => Budget.sliced_holes(height,cut,tail => Budget.prefix_holes(suffix,height,tail)),
        actual,expected,LiveProof.take_partial(seen,bottom,upper))
    case Con{+head,+tail}:
      +rows = Nat.add(seen,1n+bottom)
      +available = Live.columns(rows,suffix,tail)
      +bits = Live.prefix_bits(rows,seen,tail,upper)
      +actual = Columns.take(rows,List.append(&2,Bool,Columns.bits(rows,head),bits))
      +expected : Columns.Cut<rows> = Columns.Complete{head,bits}
      +first = Charge.prefix_debit(rows,False{},head)
      +closed = Laws.closed_holes(rows,tail)
      +open = Charge.prefix_debit(seen,False{},upper)
      +more = Budget.prefix_holes(available,rows,bits)
      +middle = Nat.add(first,more)
      +result = Nat.add(Nat.add(first,closed),open)
      Equal.trans(Nat,Budget.sliced_holes(rows,actual,next => Budget.prefix_holes(available,rows,next)),middle,result,
        Equal.cong(Columns.Cut<rows>,Nat,cut => Budget.sliced_holes(rows,cut,next => Budget.prefix_holes(available,rows,next)),
          actual,expected,ColumnProof.take_complete(rows,head,bits)),
        Equal.trans(Nat,middle,Nat.add(first,Nat.add(closed,open)),result,
          Equal.cong(Nat,Nat,Nat.add(first),more,Nat.add(closed,open),prefix_holes(seen,bottom,suffix,tail,upper)),
          Equal.sym(Nat,result,Nat.add(first,Nat.add(closed,open)),A.add_assoc(first,closed,open))))

def initial_clipped(+columns: Nat,+playable: Nat,+rows: Nat,+cap: Nat,
  +valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}) == True{} : Bool}) ->
  {Charge.budget_reading(Residual.initial(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap})) ==
    Some{Nat.min(cap,Nat.mul(columns,rows))} : Maybe<&2,Nat>}:
  +rows_valid = Bool.and(Nat.is_le(2n,rows),Bool.and(Nat.is_le(rows,playable),Nat.is_le(playable,28n)))
  +wide = E.and_left(Nat.is_le(columns,14n),rows_valid,
    E.and_right(Nat.is_le(1n,columns),Bool.and(Nat.is_le(columns,14n),rows_valid),valid))
  +area = Nat.mul(columns,rows)
  +clipped = Nat.min(cap,area)
  Equal.cong(Nat,Maybe<&2,Nat>,left => Some{left},U32.to_nat(U32.from_nat(clipped)),clipped,
    Natural.cap_conversion(cap,area,Natural.area_bound(columns,rows,wide,Natural.row_bound(columns,playable,rows,cap,valid))))

def observed_budget(+columns: Nat,+seen: Nat,+bottom: Nat,+playable: Nat,+cap: Nat,+bits: +List<Bool>,
  +valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap}) == True{} : Bool},
  +fits: {Nat.is_le(Nat.add(seen,1n+bottom),32n) == True{} : Bool}) ->
  {Charge.budget_reading(Native.reached(Catalog.CodecKey{Catalog.Dimensions{columns,playable},Nat.add(seen,1n+bottom),cap},bits)) ==
    Charge.pay(Budget.prefix_holes(columns,Nat.add(seen,1n+bottom),bits),Nat.min(cap,Nat.mul(columns,Nat.add(seen,1n+bottom)))) : Maybe<&2,Nat>}:
  +rows = Nat.add(seen,1n+bottom)
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap}
  +cost = Budget.prefix_holes(columns,rows,bits)
  +clipped = Nat.min(cap,Nat.mul(columns,rows))
  Equal.trans(Maybe<&2,Nat>,Charge.budget_reading(Native.reached(key,bits)),
    Budget.spend(cost,Charge.budget_reading(Residual.initial(key))),Charge.pay(cost,clipped),
    (%Equal.sym(Nat,rows,1n+Nat.add(seen,bottom),A.add_succ(seen,bottom)) :
      {Charge.budget_reading(Native.reached(Catalog.CodecKey{Catalog.Dimensions{columns,playable},_,cap},bits)) ==
        Budget.spend(Budget.prefix_holes(columns,_,bits),Charge.budget_reading(Residual.initial(Catalog.CodecKey{Catalog.Dimensions{columns,playable},_,cap}))) : Maybe<&2,Nat>}
     Budget.codec_residual_catalog_prefix_budget(columns,Nat.add(seen,bottom),playable,cap,bits,
       A.le_left(rows,1n+Nat.add(seen,bottom),32n,A.add_succ(seen,bottom),fits))),
    Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,Budget.spend(cost),Charge.budget_reading(Residual.initial(key)),Some{clipped},
      initial_clipped(columns,playable,rows,cap,valid)))

def Spent(+closed: Nat,+partial: Nat,+start: Nat,result: Maybe<&2,Nat>) -> Data:
  match result:
    case None{}: Unit
    case Some{left}: {Nat.add(closed,Nat.add(left,partial)) == start : Nat}

def pay_balance(+closed: Nat,+partial: Nat,+start: Nat,allowed: Bool,
  exact: {allowed == Nat.is_le(Nat.add(closed,partial),start) : Bool}) ->
  Spent(closed,partial,start,Charge.pay_if(allowed,Nat.add(closed,partial),start)):
  match allowed:
    case False{}: Unit{}
    case True{}:
      +charge = Nat.add(closed,partial)
      +left = Nat.sub(start,charge)
      Equal.trans(Nat,Nat.add(closed,Nat.add(left,partial)),Nat.add(charge,left),start,
        Equal.trans(Nat,Nat.add(closed,Nat.add(left,partial)),Nat.add(closed,Nat.add(partial,left)),Nat.add(charge,left),
          Equal.cong(Nat,Nat,Nat.add(closed),Nat.add(left,partial),Nat.add(partial,left),A.add_comm(left,partial)),
          Equal.sym(Nat,Nat.add(charge,left),Nat.add(closed,Nat.add(partial,left)),A.add_assoc(closed,partial,left))),
        A.sub_partition(start,charge,Equal.sym(Bool,True{},Nat.is_le(charge,start),exact)))

def balance_state(+seen: Nat,+open: Nat,+suffix: Nat,+modulus: Nat,+upper: Word(seen),+closed: Nat,+clipped: Nat,+state: Residual.State,
  +inside: {Nat.is_le(seen,32n) == True{} : Bool},
  current: Live.Current(Charge.pack_prefix(seen,0,upper),state),
  budget: Spent(closed,Charge.prefix_debit(seen,False{},upper),clipped,Charge.budget_reading(state))) ->
  Laws.Balance(Nat.add(seen,open),open,suffix,modulus,closed,clipped,state):
  match state:
    case Residual.Rejected{}: Unit{}
    case Residual.Live{+common,+occupied,+packed,+left,+residue}:
      +rows = Nat.add(seen,open)
      +expected = Charge.pack_prefix(seen,0,upper)
      +actual = Laws.remaining_cap(rows,open,suffix,modulus,common,occupied,packed,left,residue)
      +converted = Laws.remaining_cap(rows,open,suffix,modulus,common,occupied,expected,left,residue)
      +partial = Charge.prefix_debit(seen,False{},upper)
      +exact = Equal.trans(Nat,actual,converted,Nat.add(U32.to_nat(left),partial),
        Equal.cong(U32,Nat,c => Laws.remaining_cap(rows,open,suffix,modulus,common,occupied,c,left,residue),packed,expected,current),
        Charge.codec_restored_prefix_charge_exact(seen,upper,rows,suffix,modulus,open,common,occupied,left,residue,inside))
      Equal.trans(Nat,Nat.add(closed,actual),Nat.add(closed,Nat.add(U32.to_nat(left),partial)),clipped,
        Equal.cong(Nat,Nat,Nat.add(closed),actual,Nat.add(U32.to_nat(left),partial),exact),budget)

def Laws.codec_row_sweep_live_restored_budget(seen,bottom,suffix,playable,cap,modulus,done,upper,valid):
  +rows = Nat.add(seen,1n+bottom)
  +columns = Live.columns(rows,suffix,done)
  +area = Nat.mul(columns,rows)
  +clipped = Nat.min(cap,area)
  +closed = Laws.closed_holes(rows,done)
  +partial = Charge.prefix_debit(seen,False{},upper)
  +cost = Nat.add(closed,partial)
  +bits = Live.prefix_bits(rows,seen,done,upper)
  +state = Native.reached(Live.key(rows,suffix,done,playable,cap),bits)
  +fits = A.le_trans(rows,28n,32n,Natural.row_bound(columns,playable,rows,cap,valid),{==})
  +inside = A.le_trans(seen,rows,32n,Physical.leading_sum_le(seen,1n+bottom),fits)
  +read = Charge.budget_reading(state)
  +evidence = Equal.trans(Maybe<&2,Nat>,read,Charge.pay(Budget.prefix_holes(columns,rows,bits),clipped),Charge.pay(cost,clipped),
    observed_budget(columns,seen,bottom,playable,cap,bits,valid,fits),
    Equal.cong(Nat,Maybe<&2,Nat>,v => Charge.pay(v,clipped),Budget.prefix_holes(columns,rows,bits),cost,
      prefix_holes(seen,bottom,suffix,done,upper)))
  balance_state(seen,1n+bottom,suffix,modulus,upper,closed,clipped,state,inside,
    Live.codec_row_sweep_live_partial_column(seen,bottom,suffix,playable,cap,done,upper),
    (%Equal.sym(Maybe<&2,Nat>,read,Charge.pay(cost,clipped),evidence) : Spent(closed,partial,clipped,_)
      pay_balance(closed,partial,clipped,Nat.is_le(cost,clipped),{==})))
