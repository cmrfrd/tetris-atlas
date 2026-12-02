import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecHoleBoundLaws.bend as Bound
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepDebitReplayLaws.bend as Laws
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepHoleGeometry.bend as HolesProof
import ./CodecRowSweepHoleGeometryLaws.bend as Holes
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepPhysical.bend as Physical
import ./CodecRowSweepReplay.bend as ReplayProof
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

def debit_cons(+n: Nat,+marked: Word(n),first: Bool,+old: Nat,+cells: Word(n),fill: Bool) ->
  {History.debit(n,marked,first,old,cells,fill) ==
    Nat.add(old,Labels.dropped(1n+n,WCon{first,marked},WCon{fill,cells})) : Nat}:
  match first fill:
    case False{} _: A.add_zero(Nat.add(old,Labels.dropped(n,marked,cells)))
    case True{} True{}: A.add_zero(Nat.add(old,Labels.dropped(n,marked,cells)))
    case True{} False{}:
      +total = Nat.add(old,Labels.dropped(n,marked,cells))
      Equal.trans(Nat,Nat.add(total,1n),1n+Nat.add(total,0n),Nat.add(old,1n+Labels.dropped(n,marked,cells)),
        A.add_succ(total,0n),
        Equal.trans(Nat,1n+Nat.add(total,0n),1n+total,Nat.add(old,1n+Labels.dropped(n,marked,cells)),
          Equal.cong(Nat,Nat,x => 1n+x,Nat.add(total,0n),total,A.add_zero(total)),
          Equal.sym(Nat,Nat.add(old,1n+Labels.dropped(n,marked,cells)),1n+total,A.add_succ(old,Labels.dropped(n,marked,cells)))))

def spent_exact(+n: Nat,+started: Word(n),+first: Bool,+old: Nat,+cells: Word(n),+fill: Bool,+marked: Word(1n+n),+prior: Nat,
  seen: {WCon{first,started} == marked : Word(1n+n)},paid: {old == prior : Nat}) ->
  {History.debit(n,started,first,old,cells,fill) == Nat.add(prior,Labels.dropped(1n+n,marked,WCon{fill,cells})) : Nat}:
  +actual : Word(1n+n) = WCon{first,started}
  +row : Word(1n+n) = WCon{fill,cells}
  +a = Labels.dropped(1n+n,actual,row)
  +b = Labels.dropped(1n+n,marked,row)
  Equal.trans(Nat,History.debit(n,started,first,old,cells,fill),Nat.add(old,a),Nat.add(prior,b),
    debit_cons(n,started,first,old,cells,fill),
    Equal.trans(Nat,Nat.add(old,a),Nat.add(prior,a),Nat.add(prior,b),
      Equal.cong(Nat,Nat,x => Nat.add(x,a),old,prior,paid),
      Equal.cong(Word(1n+n),Nat,x => Nat.add(prior,Labels.dropped(1n+n,x,row)),actual,marked,seen)))

def measured_admit(+n: Nat,passes: Bool,+started: Word(n),+first: Bool,+holes: Nat,residue: Nat) ->
  Laws.Measured(n,WCon{first,started},holes,History.admit(n,passes,History.Partial{started,first,holes,residue})):
  match passes:
    case False{}: Unit{}
    case True{}: ({==},{==})

def measured_step(+n: Nat,+context: Trace.Context,+before: Maybe<&2,History.Partial<n>>,+cells: Word(n),+fill: Bool,fixed: Bool,
  +marked: Word(1n+n),+prior: Nat,measure: Laws.Measured(n,marked,prior,before)) ->
  Laws.Measured(n,Word.or(1n+n,marked,WCon{fill,cells}),Nat.add(prior,Labels.dropped(1n+n,marked,WCon{fill,cells})),
    Replay.place_checked(n,context,before,cells,fill,fixed,True{})):
  match context before fixed:
    case _ None{} _: Unit{}
    case _ _ False{}: Unit{}
    case Trace.Context{+cap,+quota,_,_,_,_} Some{History.Partial{+started,+first,+old,+residue}} True{}:
      (+seen,paid) = measure
      +word : Word(1n+n) = WCon{fill,cells}
      +actual : Word(1n+n) = WCon{first,started}
      +spent = History.debit(n,started,first,old,cells,fill)
      +target = Nat.add(prior,Labels.dropped(1n+n,marked,word))
      +count = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +admitted = Bool.and(Nat.is_le(spent,cap),True{})
      +next = History.admit(n,admitted,History.Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,count),1n+quota)})
      +mark = Equal.cong(Word(1n+n),Word(1n+n),b => Word.or(1n+n,b,word),actual,marked,seen)
      %mark : Laws.Measured(n,_,target,next)
      %spent_exact(n,started,first,old,cells,fill,marked,prior,seen,paid) : Laws.Measured(n,Word.or(1n+n,actual,word),_,next)
      measured_admit(n,admitted,Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,count),1n+quota))

def Laws.codec_row_sweep_debit_replay_measure(height,n,rows,context,at):
  match height rows:
    case 0n Unit{}: ({==},{==})
    case 1n++k Grid.Line{WCon{+fill,+cells},+above}:
      +marked = Grid.row_union(1n+n,Grid.row_words(k,1n+n,above))
      +prior = Holes.holes(k,1n+n,above)
      measured_step(n,context,Replay.replay_checks(k,n,above,context,1n+at),cells,fill,
        Replay.allowed(Trace.row(context,at),fill),marked,prior,
        Laws.codec_row_sweep_debit_replay_measure(k,n,above,context,1n+at))

def paid_admit(+n: Nat,passes: Bool,next: History.Partial<n>) ->
  {Maybe.is_some(&2,History.Partial<n>,History.admit(n,Bool.and(passes,True{}),next)) == passes : Bool}:
  match passes:
    case False{}: {==}
    case True{}: {==}

def paid_step(+n: Nat,+context: Trace.Context,+before: Maybe<&2,History.Partial<n>>,+cells: Word(n),+fill: Bool,fixed: Bool,
  +marked: Word(1n+n),+prior: Nat,measure: Laws.Measured(n,marked,prior,before)) ->
  {Maybe.is_some(&2,History.Partial<n>,Replay.place_checked(n,context,before,cells,fill,fixed,True{})) ==
    Bool.and(Maybe.is_some(&2,History.Partial<n>,before),
      Bool.and(fixed,Nat.is_le(Nat.add(prior,Labels.dropped(1n+n,marked,WCon{fill,cells})),Replay.hole_cap(context)))) : Bool}:
  match context before fixed:
    case _ None{} _: {==}
    case _ Some{History.Partial{_,_,_,_}} False{}: {==}
    case Trace.Context{+cap,+quota,_,_,_,_} Some{History.Partial{+started,+first,+old,+residue}} True{}:
      (seen,paid) = measure
      +spent = History.debit(n,started,first,old,cells,fill)
      +target = Nat.add(prior,Labels.dropped(1n+n,marked,WCon{fill,cells}))
      +count = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +affordable = Nat.is_le(spent,cap)
      +next : History.Partial<n> = History.Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,count),1n+quota)}
      Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,History.admit(n,Bool.and(affordable,True{}),next)),
        affordable,Nat.is_le(target,cap),paid_admit(n,affordable,next),
        Equal.cong(Nat,Bool,x => Nat.is_le(x,cap),spent,target,spent_exact(n,started,first,old,cells,fill,marked,prior,seen,paid)))

def fold_budget(older: Bool,bit: Bool,prior: Bool,after: Bool,
  allows: {after == True{} : Bool} -> {prior == True{} : Bool}) ->
  {Bool.and(Bool.and(older,prior),Bool.and(bit,after)) == Bool.and(Bool.and(bit,older),after) : Bool}:
  match older bit prior after:
    case False{} False{} _ _: {==}
    case False{} True{} _ _: {==}
    case True{} False{} False{} _: {==}
    case True{} False{} True{} _: {==}
    case True{} True{} False{} False{}: {==}
    case True{} True{} False{} True{}: allows({==})
    case True{} True{} True{} _: {==}

def cutoff_step(+height: Nat,+n: Nat,+rows: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat,
  +cells: Word(n),+fill: Bool,prior_check: {Maybe.is_some(&2,History.Partial<n>,Replay.replay_checks(height,n,rows,context,1n+at)) ==
    Bool.and(Replay.fixed_cells(height,n,rows,context,1n+at),Nat.is_le(Holes.holes(height,1n+n,rows),Replay.hole_cap(context))) : Bool}) ->
  {Maybe.is_some(&2,History.Partial<n>,Replay.replay_checks(1n+height,n,Grid.Line{WCon{fill,cells},rows},context,at)) ==
    Bool.and(Replay.fixed_cells(1n+height,n,Grid.Line{WCon{fill,cells},rows},context,at),
      Nat.is_le(Holes.holes(1n+height,1n+n,Grid.Line{WCon{fill,cells},rows}),Replay.hole_cap(context))) : Bool}:
  +marked = Grid.row_union(1n+n,Grid.row_words(height,1n+n,rows))
  +before = Holes.holes(height,1n+n,rows)
  +debit = Labels.dropped(1n+n,marked,WCon{fill,cells})
  +after = Nat.add(before,debit)
  +saved = Replay.replay_checks(height,n,rows,context,1n+at)
  +earlier = Maybe.is_some(&2,History.Partial<n>,saved)
  +budget = Replay.hole_cap(context)
  +older = Replay.fixed_cells(height,n,rows,context,1n+at)
  +bit = Replay.allowed(Trace.row(context,at),fill)
  +paid = Nat.is_le(after,budget)
  +old_budget = Nat.is_le(before,budget)
  +rest = Bool.and(bit,paid)
  +guard = Bool.and(older,old_budget)
  +next = Replay.place_checked(n,context,saved,cells,fill,bit,True{})
  +target = Bool.and(Bool.and(bit,older),paid)
  Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,next),Bool.and(earlier,rest),target,
    paid_step(n,context,saved,cells,fill,bit,marked,before,Laws.codec_row_sweep_debit_replay_measure(height,n,rows,context,1n+at)),
    Equal.trans(Bool,Bool.and(earlier,rest),Bool.and(guard,rest),target,
      Equal.cong(Bool,Bool,x => Bool.and(x,rest),earlier,guard,prior_check),
      fold_budget(older,bit,old_budget,paid,q => A.le_trans(before,after,budget,Physical.leading_sum_le(before,debit),q))))

def replay_budget(+height: Nat,+n: Nat,rows: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat) ->
  {Maybe.is_some(&2,History.Partial<n>,Replay.replay_checks(height,n,rows,context,at)) ==
    Bool.and(Replay.fixed_cells(height,n,rows,context,at),Nat.is_le(Holes.holes(height,1n+n,rows),Replay.hole_cap(context))) : Bool}:
  match height rows:
    case 0n Unit{}: Equal.sym(Bool,Nat.is_le(0n,Replay.hole_cap(context)),True{},A.zero_le(Replay.hole_cap(context)))
    case 1n++k Grid.Line{WCon{+fill,+cells},+above}:
      cutoff_step(k,n,above,context,at,cells,fill,replay_budget(k,n,above,context,1n+at))

def Laws.codec_row_sweep_debit_replay_budget(height,n,rows,context,at,fits):
  +fixed = Replay.fixed_cells(height,n,rows,context,at)
  +cap = Replay.hole_cap(context)
  +charged = Holes.holes(height,1n+n,rows)
  +columns = Grid.transpose(height,1n+n,rows)
  +physical = Bound.charged(Catalog.measure(Grid.native_columns(1n+n,height,columns)))
  Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,Replay.replay_checks(height,n,rows,context,at)),
    Bool.and(fixed,Nat.is_le(charged,cap)),Bool.and(fixed,Nat.is_le(physical,cap)),
    replay_budget(height,n,rows,context,at),
    Equal.cong(Nat,Bool,k => Bool.and(fixed,Nat.is_le(k,cap)),charged,physical,
      Holes.codec_row_sweep_geometry_holes(height,1n+n,rows,fits)))
