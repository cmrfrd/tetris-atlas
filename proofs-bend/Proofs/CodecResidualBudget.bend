import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecPrefixCharge.bend as Charge
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualColumns.bend as ColumnProof
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecRoofWordRoute.bend as Route
import ./CodecWide.bend as Div
import ./CodecResidualBudgetLaws.bend as Laws

def spend_zero(+balance: Maybe<&2,Nat>) -> {Laws.spend(0n,balance) == balance : Maybe<&2,Nat>}:
  match balance:
    case None{}: {==}
    case Some{left}: Charge.pay_zero(left)

def pay_successors(enough: Bool,+charge: Nat,+left: Nat) ->
  {Prefix.pay_if(enough,1n+charge,1n+left) == Prefix.pay_if(enough,charge,left) : Maybe<&2,Nat>}:
  match enough:
    case False{}: {==}
    case True{}: {==}

def pay_twice(+first: Nat,+second: Nat,+left: Nat) ->
  {Laws.spend(second,Prefix.pay(first,left)) == Prefix.pay(Nat.add(first,second),left) : Maybe<&2,Nat>}:
  match first left:
    case 0n _:
      Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,balance => Laws.spend(second,balance),
        Prefix.pay(0n,left),Some{left},Charge.pay_zero(left))
    case 1n+a 0n: {==}
    case 1n+a 1n+b:
      +total = Nat.add(a,second)
      %Equal.sym(Maybe<&2,Nat>,Prefix.pay(1n+a,1n+b),Prefix.pay(a,b),pay_successors(Nat.is_le(a,b),a,b)) :
        {Laws.spend(second,_) == Prefix.pay(1n+total,1n+b) : Maybe<&2,Nat>}
      %Equal.sym(Maybe<&2,Nat>,Prefix.pay(1n+total,1n+b),Prefix.pay(total,b),pay_successors(Nat.is_le(total,b),total,b)) :
        {Laws.spend(second,Prefix.pay(a,b)) == _ : Maybe<&2,Nat>}
      pay_twice(a,second,b)

def debit_twice(+first: Nat,+second: Nat,+balance: Maybe<&2,Nat>) ->
  {Laws.spend(second,Laws.spend(first,balance)) == Laws.spend(Nat.add(first,second),balance) : Maybe<&2,Nat>}:
  match balance:
    case None{}: {==}
    case Some{left}: pay_twice(first,second,left)

def current_from(columns: Prefix.PackedColumns) -> U32:
  Prefix.PackedColumns{_,_,current} = columns
  current

def step_budget(+rows: Nat,+modulus: U32,+remaining: Nat,+state: Residual.State,+bit: Bool,+current: U32,+common: U32,+occupied: U32,
  seen: Columns.Seen(Prefix.PackedColumns{common,occupied,current},state)) ->
  {Prefix.budget_reading(Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)) ==
    Laws.spend(Prefix.debit(U32.is_ne(current,0),bit),Prefix.budget_reading(state)) : Maybe<&2,Nat>}:
  match state:
    case Residual.Rejected{}: {==}
    case Residual.Live{+a,+b,+actual,+left,+residue}:
      +paid = Prefix.pay(Prefix.debit(U32.is_ne(actual,0),bit),U32.to_nat(left))
      +want = Prefix.pay(Prefix.debit(U32.is_ne(current,0),bit),U32.to_nat(left))
      +observed = Prefix.budget_reading(Residual.step(Residual.Rules{rows,modulus},remaining,state,bit))
      Equal.trans(Maybe<&2,Nat>,observed,paid,want,
        Prefix.codec_residual_step_budget_exact(rows,modulus,remaining,a,b,actual,left,residue,bit),
        Equal.cong(Prefix.PackedColumns,Maybe<&2,Nat>,m => Prefix.pay(Prefix.debit(U32.is_ne(current_from(m),0),bit),U32.to_nat(left)),
          Prefix.PackedColumns{a,b,actual},Prefix.PackedColumns{common,occupied,current},seen))

def retained_open(+rows: Nat,+modulus: U32,+remaining: Nat,+state: Residual.State,+bit: Bool,+current: U32,+common: U32,+occupied: U32,
  seen: Columns.Seen(Prefix.PackedColumns{common,occupied,current},state),
  stays_open: {Residual.closes_column(rows,remaining) == False{} : Bool}) ->
  Columns.Seen(Prefix.PackedColumns{common,occupied,Residual.append_cell(bit,current)},
    Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)):
  +next = Residual.step(Residual.Rules{rows,modulus},remaining,state,bit)
  %stays_open : Columns.Seen(ColumnProof.after_bit(_,bit,Prefix.PackedColumns{common,occupied,current}),next)
  ColumnProof.step_shape(rows,modulus,remaining,bit,Prefix.PackedColumns{common,occupied,current},state,seen)

def Laws.codec_residual_column_budget(n,quota,modulus,suffix,unread,word,common,occupied,current,state,fits,space,seen):
  match n word:
    case 0n WNil{}:
      +rows = {1n+quota : Nat}
      +remainder = Nat.add(unread,Nat.mul(suffix,rows))
      +start : Sweep.Cursor = Sweep.Cursor{Residual.Rules{rows,modulus},state}
      +balance = Prefix.budget_reading(state)
      Equal.trans(Maybe<&2,Nat>,Laws.budget(Dense.restrict(remainder,start,[])),balance,Laws.spend(0n,balance),
        Equal.cong(Sweep.Cursor,Maybe<&2,Nat>,Laws.budget,Dense.restrict(remainder,start,[]),start,Route.restrict_empty(remainder,start)),
        Equal.sym(Maybe<&2,Nat>,Laws.spend(0n,balance),balance,spend_zero(balance)))
    case 1n WCon{+bit,WNil{}}:
      +rows = {1n+quota : Nat}
      +rest = Nat.add(unread,Nat.mul(suffix,rows))
      +next = Residual.step(Residual.Rules{rows,modulus},rest,state,bit)
      +after : Sweep.Cursor = Sweep.Cursor{Residual.Rules{rows,modulus},next}
      +debit = Prefix.debit(U32.is_ne(current,0),bit)
      +balance = Prefix.budget_reading(state)
      %Equal.sym(Nat,Nat.add(debit,0n),debit,A.add_zero(debit)) :
        {Laws.budget(Dense.restrict(rest,after,[])) == Laws.spend(_,balance) : Maybe<&2,Nat>}
      Equal.trans(Maybe<&2,Nat>,Laws.budget(Dense.restrict(rest,after,[])),Prefix.budget_reading(next),Laws.spend(debit,balance),
        Equal.cong(Sweep.Cursor,Maybe<&2,Nat>,Laws.budget,Dense.restrict(rest,after,[]),after,Route.restrict_empty(rest,after)),
        step_budget(rows,modulus,rest,state,bit,current,common,occupied,seen))
    case 2n+k WCon{+bit,+tail}:
      +rows = {1n+quota : Nat}
      +rem = Nat.add(1n+k,Nat.add(unread,Nat.mul(suffix,rows)))
      +next = Residual.step(Residual.Rules{rows,modulus},rem,state,bit)
      +after = Residual.append_cell(bit,current)
      +started = U32.is_ne(current,0)
      +first = Prefix.debit(started,bit)
      +last = Prefix.prefix_debit(1n+k,Bool.or(bit,started),tail)
      +balance = Prefix.budget_reading(state)
      +paid = Prefix.budget_reading(next)
      +new_started = U32.is_ne(after,0)
      +end = Laws.budget(Dense.restrict(rem,Sweep.Cursor{Residual.Rules{rows,modulus},next},Columns.bits(1n+k,tail)))
      +charged = Prefix.prefix_debit(1n+k,new_started,tail)
      +open = ColumnProof.portion_tail(quota,suffix,unread,1n+k,fits)
      +tail_fits = A.le_step(Nat.add(1n+k,unread),quota,fits)
      +tail_room = Charge.fits_after(bit,current,1n+k,space)
      presence = Charge.append_presence(bit,current,Charge.can_append(Game.height(current),1n+k,space))
      first_pay = step_budget(rows,modulus,rem,state,bit,current,common,occupied,seen)
      Equal.trans(Maybe<&2,Nat>,end,Laws.spend(charged,paid),Laws.spend(Nat.add(first,last),balance),
        Laws.codec_residual_column_budget(1n+k,quota,modulus,suffix,unread,tail,common,occupied,after,next,tail_fits,tail_room,
          retained_open(rows,modulus,rem,state,bit,current,common,occupied,seen,open)),
        Equal.trans(Maybe<&2,Nat>,Laws.spend(charged,paid),Laws.spend(last,Laws.spend(first,balance)),Laws.spend(Nat.add(first,last),balance),
          Equal.trans(Maybe<&2,Nat>,Laws.spend(charged,paid),Laws.spend(last,paid),Laws.spend(last,Laws.spend(first,balance)),
            Equal.cong(Bool,Maybe<&2,Nat>,s => Laws.spend(Prefix.prefix_debit(1n+k,s,tail),paid),new_started,Bool.or(bit,started),presence),
            Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,b => Laws.spend(last,b),paid,Laws.spend(first,balance),first_pay)),
          debit_twice(first,last,balance)))

def PrefixBudget(+columns: Nat,+quota: Nat,+modulus: U32) -> Type:
  @+bits: +List<Bool> -> @+state: Residual.State -> @+common: U32 -> @+occupied: U32 ->
    Columns.Seen(Prefix.PackedColumns{common,occupied,0},state) ->
    {Laws.budget(Dense.restrict(ColumnProof.remaining(columns,quota),ColumnProof.cursor(quota,modulus,state),bits)) ==
      Laws.spend(Laws.prefix_holes(columns,1n+quota,bits),Prefix.budget_reading(state)) : Maybe<&2,Nat>}

def cut_budget(+left: Nat,+quota: Nat,+modulus: U32,+state: Residual.State,+common: U32,+occupied: U32,
  +cut: Columns.Cut<1n+quota>,+room: {Nat.is_le(1n+quota,32n) == True{} : Bool},
  +seen: Columns.Seen(Prefix.PackedColumns{common,occupied,0},state),previous: PrefixBudget(left,quota,modulus)) ->
  {Laws.budget(Dense.restrict(ColumnProof.remaining(1n+left,quota),ColumnProof.cursor(quota,modulus,state),Columns.restore(1n+quota,cut))) ==
    Laws.spend(Laws.sliced_holes(1n+quota,cut,tail => Laws.prefix_holes(left,1n+quota,tail)),Prefix.budget_reading(state)) : Maybe<&2,Nat>}:
  match cut:
    case Columns.Complete{+head,+tail}:
      +height = {1n+quota : Nat}
      +rules : Residual.Rules = Residual.Rules{height,modulus}
      +start = ColumnProof.cursor(quota,modulus,state)
      +rest = ColumnProof.remaining(left,quota)
      +joined = Dense.restrict(Nat.add(height,rest),start,List.append(&2,Bool,Columns.bits(height,head),tail))
      +first = Columns.fields(Dense.restrict(Nat.add(height,rest),start,Columns.bits(height,head)))
      +split = Dense.restrict(rest,ColumnProof.cursor(quota,modulus,first),tail)
      +packed = Prefix.pack_prefix(height,0,head)
      +mask = U32.and(common,packed)
      +filled = U32.or(occupied,packed)
      +initial = Prefix.budget_reading(state)
      +balance = Prefix.budget_reading(first)
      +first_debit = Prefix.prefix_debit(height,False{},head)
      +rest_debit = Laws.prefix_holes(left,height,tail)
      first_paid = Laws.codec_residual_column_budget(height,quota,modulus,left,0n,head,common,occupied,0,state,
        ColumnProof.fits(height),room,seen)
      rest_paid = previous(tail,first,mask,filled,
        Columns.codec_residual_column_portion(height,quota,modulus,left,0n,head,
          Prefix.PackedColumns{common,occupied,0},state,ColumnProof.fits(height),seen))
      Equal.trans(Maybe<&2,Nat>,Laws.budget(joined),Laws.budget(split),Laws.spend(Nat.add(first_debit,rest_debit),initial),
        Equal.cong(Sweep.Cursor,Maybe<&2,Nat>,Laws.budget,joined,split,
          ColumnProof.before_tail(height,rest,head,rules,state,tail)),
        Equal.trans(Maybe<&2,Nat>,Laws.budget(split),Laws.spend(rest_debit,balance),Laws.spend(Nat.add(first_debit,rest_debit),initial),rest_paid,
          Equal.trans(Maybe<&2,Nat>,Laws.spend(rest_debit,balance),Laws.spend(rest_debit,Laws.spend(first_debit,initial)),
            Laws.spend(Nat.add(first_debit,rest_debit),initial),
            Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,b => Laws.spend(rest_debit,b),balance,Laws.spend(first_debit,initial),first_paid),
            debit_twice(first_debit,rest_debit,initial))))
    case Columns.Partial{+read,+open,+word,+span}:
      +height = {1n+quota : Nat}
      +rest = ColumnProof.remaining(left,quota)
      +start = ColumnProof.cursor(quota,modulus,state)
      +read_fits = ColumnProof.slice_fits(read,1n+open,height,span)
      +read_room = A.le_trans(read,height,32n,
        A.le_right(read,Nat.add(read,1n+open),height,span,Div.le_append(read,1n+open)),room)
      %ColumnProof.partial_extent(read,1n+open,height,rest,span) :
        {Laws.budget(Dense.restrict(_,start,Columns.bits(read,word))) ==
          Laws.spend(Prefix.prefix_debit(read,False{},word),Prefix.budget_reading(state)) : Maybe<&2,Nat>}
      Laws.codec_residual_column_budget(read,quota,modulus,left,1n+open,word,common,occupied,0,state,read_fits,read_room,seen)

def native_budget(+columns: Nat,+quota: Nat,+modulus: U32,+bits: +List<Bool>,+state: Residual.State,
  +common: U32,+occupied: U32,+room: {Nat.is_le(1n+quota,32n) == True{} : Bool},
  seen: Columns.Seen(Prefix.PackedColumns{common,occupied,0},state)) ->
  {Laws.budget(Dense.restrict(ColumnProof.remaining(columns,quota),ColumnProof.cursor(quota,modulus,state),bits)) ==
    Laws.spend(Laws.prefix_holes(columns,1n+quota,bits),Prefix.budget_reading(state)) : Maybe<&2,Nat>}:
  match columns:
    case 0n: Equal.sym(Maybe<&2,Nat>,Laws.spend(0n,Prefix.budget_reading(state)),Prefix.budget_reading(state),spend_zero(Prefix.budget_reading(state)))
    case 1n+left:
      +height = {1n+quota : Nat}
      +cut = Columns.take(height,bits)
      %ColumnProof.restore_take(height,bits) :
        {Laws.budget(Dense.restrict(ColumnProof.remaining(1n+left,quota),ColumnProof.cursor(quota,modulus,state),_)) ==
          Laws.spend(Laws.prefix_holes(1n+left,height,bits),Prefix.budget_reading(state)) : Maybe<&2,Nat>}
      cut_budget(left,quota,modulus,state,common,occupied,cut,room,seen,
        +more => +next => +mask => +filled => evidence => native_budget(left,quota,modulus,more,next,mask,filled,room,evidence))

def Laws.codec_residual_catalog_prefix_budget(columns,quota,playable,holes,prefix,room):
  +height = {1n+quota : Nat}
  +key : Catalog.Key = Catalog.CodecKey{Catalog.Dimensions{columns,playable},height,holes}
  +modulus = U32.from_nat(Catalog.cell_modulus(Nat.mod(columns,4n)))
  native_budget(columns,quota,modulus,prefix,Residual.initial(key),Columns.seed(height),0,room,{==})
