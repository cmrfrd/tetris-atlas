import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ./Arithmetic.bend as A
import ./CodecFactorOrder.bend as Order
import ./CodecFactorOrderLaws.bend as Cycle
import ../Tetris/Solid.bend as Solid
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualBudget.bend as BudgetProof
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecWide.bend as Div
import ./CodecResidualResidueLaws.bend as Laws

def wraps(+quota: Nat,+after: Nat,valid: {Nat.is_le(after,quota) == True{} : Bool}) ->
  {Nat.mod(1n+Cycle.retreat(quota,after),1n+quota) == after : Nat}:
  match after:
    case 0n: Order.start_residue(quota,0n,valid)
    case 1n+k: Order.packed_residue(quota,0n,after,after,valid,{==})

def succ_residue(+quota: Nat,+count: Nat) ->
  {Nat.mod(1n+Nat.mod(count,1n+quota),1n+quota) == Nat.mod(1n+count,1n+quota) : Nat}:
  +after = Nat.mod(1n+count,1n+quota)
  %Equal.sym(Nat,Nat.mod(count,1n+quota),Cycle.retreat(quota,after),Order.mod_previous(quota,count)) :
    {Nat.mod(1n+_,1n+quota) == after : Nat}
  wraps(quota,after,Div.division_remainder_fits(quota,1n+count))

def native_step(radix: Laws.Radix,+current: Nat,valid: {Nat.is_le(current,Laws.quota(radix)) == True{} : Bool}) ->
  {Residual.one_residue(U32.from_nat(current),U32.from_nat(1n+Laws.quota(radix))) ==
    U32.from_nat(Nat.mod(1n+current,1n+Laws.quota(radix))) : U32}:
  match radix current:
    case Laws.Mod1{} 0n: {==}
    case Laws.Mod1{} 1n+k: Empty.absurd({Residual.one_residue(U32.from_nat(current),1) == U32.from_nat(Nat.mod(1n+current,1n)) : U32},A.false_true(valid))
    case Laws.Mod2{} 0n: {==}
    case Laws.Mod2{} 1n: {==}
    case Laws.Mod2{} 2n+k: Empty.absurd({Residual.one_residue(U32.from_nat(current),2) == U32.from_nat(Nat.mod(1n+current,2n)) : U32},A.false_true(valid))
    case Laws.Mod4{} 0n: {==}
    case Laws.Mod4{} 1n: {==}
    case Laws.Mod4{} 2n: {==}
    case Laws.Mod4{} 3n: {==}
    case Laws.Mod4{} 4n+k: Empty.absurd({Residual.one_residue(U32.from_nat(current),4) == U32.from_nat(Nat.mod(1n+current,4n)) : U32},A.false_true(valid))

def residue(+radix: Laws.Radix,+count: Nat) -> U32:
  U32.from_nat(Nat.mod(count,1n+Laws.quota(radix)))

def advance(+radix: Laws.Radix,+count: Nat) ->
  {Residual.one_residue(residue(radix,count),U32.from_nat(1n+Laws.quota(radix))) == residue(radix,1n+count) : U32}:
  +quota = Laws.quota(radix)
  +before = Nat.mod(count,1n+quota)
  +middle = Nat.mod(1n+before,1n+quota)
  Equal.trans(U32,Residual.one_residue(residue(radix,count),U32.from_nat(1n+quota)),U32.from_nat(middle),residue(radix,1n+count),
    native_step(radix,before,Div.division_remainder_fits(quota,count)),
    Equal.cong(Nat,U32,U32.from_nat,middle,Nat.mod(1n+count,1n+quota),succ_residue(quota,count)))

def retained(close: Bool,+common: U32,+occupied: U32,+current: U32,+budget: U32,+seen: U32,+expected: U32,
  exact: {seen == expected : U32}) ->
  Laws.Seen(expected,Residual.complete_column(close,common,occupied,current,budget,seen)):
  match close:
    case False{}: exact
    case True{}: exact

def after_zero(occupied: Bool,empty: Bool,+close: Bool,+common: U32,+filled: U32,+current: U32,+budget: U32,
  +seen: U32,+expected: U32,exact: {seen == expected : U32}) ->
  Laws.Seen(expected,Residual.place_zero(occupied,empty,close,common,filled,current,budget,seen)):
  match occupied empty:
    case True{} True{}: Unit{}
    case True{} False{}: retained(close,common,filled,Residual.append_cell(False{},current),U32.sub(budget,1),seen,expected,exact)
    case False{} _: retained(close,common,filled,Residual.append_cell(False{},current),budget,seen,expected,exact)

def step_seen(+radix: Laws.Radix,+count: Nat,+rows: Nat,+remaining: Nat,bit: Bool,+state: Residual.State,
  seen: Laws.Seen(residue(radix,count),state)) ->
  Laws.Seen(residue(radix,Nat.add(Cells.weight(bit),count)),
    Residual.step(Residual.Rules{rows,U32.from_nat(1n+Laws.quota(radix))},remaining,state,bit)):
  match bit state:
    case _ Residual.Rejected{}: Unit{}
    case False{} Residual.Live{+common,+filled,+current,+budget,+r}:
      after_zero(U32.is_ne(current,0),U32.is_zero(budget),Residual.closes_column(rows,remaining),common,filled,current,budget,r,residue(radix,count),seen)
    case True{} Residual.Live{+common,+filled,+current,+budget,+r}:
      +modulus = U32.from_nat(1n+Laws.quota(radix))
      +before = residue(radix,count)
      +expected = residue(radix,1n+count)
      retained(Residual.closes_column(rows,remaining),common,filled,Residual.append_cell(True{},current),budget,
        Residual.one_residue(r,modulus),expected,
        Equal.trans(U32,Residual.one_residue(r,modulus),Residual.one_residue(before,modulus),expected,
          Equal.cong(U32,U32,value => Residual.one_residue(value,modulus),r,before,seen),advance(radix,count)))

def zero(radix: Laws.Radix) -> {residue(radix,0n) == 0 : U32}:
  match radix:
    case Laws.Mod1{}: {==}
    case Laws.Mod2{}: {==}
    case Laws.Mod4{}: {==}

def native_residue(+remaining: Nat,+bits: +List<Bool>,+radix: Laws.Radix,+count: Nat,+rows: Nat,+state: Residual.State,
  seen: Laws.Seen(residue(radix,count),state)) ->
  Laws.Seen(residue(radix,Nat.add(count,Laws.cells(remaining,bits))),
    Columns.fields(Dense.restrict(remaining,Sweep.Cursor{Residual.Rules{rows,U32.from_nat(1n+Laws.quota(radix))},state},bits))):
  match remaining bits:
    case 1n++k Con{False{},+tail}:
      +next = Residual.step(Residual.Rules{rows,U32.from_nat(1n+Laws.quota(radix))},k,state,False{})
      native_residue(k,tail,radix,count,rows,next,step_seen(radix,count,rows,k,False{},state,seen))
    case 1n++k Con{True{},+tail}:
      +next = Residual.step(Residual.Rules{rows,U32.from_nat(1n+Laws.quota(radix))},k,state,True{})
      %Equal.sym(Nat,Nat.add(count,1n+Laws.cells(k,tail)),1n+Nat.add(count,Laws.cells(k,tail)),A.add_succ(count,Laws.cells(k,tail))) :
        Laws.Seen(residue(radix,_),Columns.fields(Dense.restrict(k,
          Sweep.Cursor{Residual.Rules{rows,U32.from_nat(1n+Laws.quota(radix))},next},tail)))
      native_residue(k,tail,radix,1n+count,rows,next,step_seen(radix,count,rows,k,True{},state,seen))
    case 0n _: %Equal.sym(Nat,Nat.add(count,0n),count,A.add_zero(count)) : Laws.Seen(residue(radix,_),state)
                seen
    case 1n+k Nil{}: %Equal.sym(Nat,Nat.add(count,0n),count,A.add_zero(count)) : Laws.Seen(residue(radix,_),state)
                    seen

def catalog_modulus(+remainder: Nat) -> {1n+Laws.quota(Laws.select(remainder)) == Catalog.cell_modulus(remainder) : Nat}:
  match remainder:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n+k: {==}

def Laws.codec_residual_catalog_prefix_residue(key,prefix):
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{+columns,+playable},+rows,+holes}:
      +r = Nat.mod(columns,4n)
      +radix = Laws.select(r)
      +initial = Residual.initial(key)
      +span = Catalog.width(key)
      %catalog_modulus(r) :
        Laws.Seen(U32.from_nat(Nat.mod(Laws.cells(span,prefix),_)),
          Columns.fields(Dense.restrict(span,Sweep.Cursor{Residual.Rules{rows,U32.from_nat(_)},initial},prefix)))
      native_residue(span,prefix,radix,0n,rows,initial,Equal.sym(U32,residue(radix,0n),0,zero(radix)))

def rejected_mask(mask: Prefix.PackedColumns,expected: U32) -> {False{} == Laws.observed_accepts(mask,None{},expected) : Bool}:
  match mask:
    case Prefix.PackedColumns{_,_,_}: {==}

def accept_observations(+state: Residual.State,+mask: Prefix.PackedColumns,+budget: Maybe<&2,Nat>,+expected: U32,
  geometry: Columns.Seen(mask,state),payment: {Prefix.budget_reading(state) == budget : Maybe<&2,Nat>},
  occupancy: Laws.Seen(expected,state)) ->
  {Residual.accepts(state) == Laws.observed_accepts(mask,budget,expected) : Bool}:
  match state:
    case Residual.Rejected{}:
      %payment : {False{} == Laws.observed_accepts(mask,_,expected) : Bool}
      rejected_mask(mask,expected)
    case Residual.Live{+common,+occupied,+current,+left,+residue}:
      %payment : {Residual.accepts(state) == Laws.observed_accepts(mask,_,expected) : Bool}
      %geometry : {Residual.accepts(state) == Laws.observed_accepts(_,Some{U32.to_nat(left)},expected) : Bool}
      %occupancy : {Residual.accepts(state) ==
        Laws.observed_accepts(Prefix.PackedColumns{common,occupied,current},Some{U32.to_nat(left)},_) : Bool}
      {==}

def Laws.codec_residual_catalog_observed_acceptance(columns,quota,playable,holes,prefix,room):
  +rows = {1n+quota : Nat}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,holes}
  +packed = Columns.observe(columns,rows,prefix,Columns.seed(rows),0)
  +paid = Budget.spend(Budget.prefix_holes(columns,rows,prefix),Prefix.budget_reading(Residual.initial(key)))
  +count = Laws.cells(Catalog.width(key),prefix)
  +residue = U32.from_nat(Nat.mod(count,Catalog.cell_modulus(Laws.catalog_remainder(key))))
  accept_observations(Laws.reached(key,prefix),packed,paid,residue,
    Columns.codec_residual_catalog_prefix_geometry(columns,quota,playable,holes,prefix),
    Budget.codec_residual_catalog_prefix_budget(columns,quota,playable,holes,prefix,room),
    Laws.codec_residual_catalog_prefix_residue(key,prefix))
