import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowSweepLabelStats.bend as Stats
import ./CodecRoofBandRows.bend as Band
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowGateLaws.bend as Gate
import ./CodecRowSweepRowPlane.bend as PlaneProof
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepSplitStepLaws.bend as Laws
import ./CodecRowSweepStarted.bend as StartedProof
import ./CodecRowSweepStartedLaws.bend as Started
import ./CodecRowSweepTraceLaws.bend as Trace
import ./Reflection.bend as Reflect

def pending_nonempty(+n: Nat,+first: Bool,+started: Word(n)) ->
  {Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))) == Masks.reduce(False{},1n+n,WCon{first,started}) : Bool}:
  +count = Nat.is_lt(0n,Cells.count(n,started))
  +tail = Masks.reduce(False{},n,started)
  Equal.trans(Bool,Bool.or(first,count),Bool.or(first,tail),Bool.or(tail,first),
    Equal.cong(Bool,Bool,Bool.or(first),count,tail,Equal.sym(Bool,tail,count,Band.row_nonempty(n,started))),
    Reflect.or_comm(first,tail))

def higher_exact(+done: Nat,+n: Nat,+higher: Nat,+above_closed: Grid.Grid(higher,done),+above_open: Grid.Grid(higher,1n+n),
  +first: Bool,+started: Word(n),
  seen: {WCon{first,started} == Grid.row_union(1n+n,Grid.row_words(higher,1n+n,above_open)) : Word(1n+n)}) ->
  {Bool.or(Plane.occupied(higher,done,above_closed),Bool.or(first,Nat.is_lt(0n,Cells.count(n,started)))) ==
    Plane.occupied(higher,Nat.add(done,1n+n),Plane.join_rows(higher,done,1n+n,above_closed,above_open)) : Bool}:
  +closed = Plane.occupied(higher,done,above_closed)
  +open = Plane.occupied(higher,1n+n,above_open)
  +total = Plane.occupied(higher,Nat.add(done,1n+n),Plane.join_rows(higher,done,1n+n,above_closed,above_open))
  +combined = Grid.row_union(1n+n,Grid.row_words(higher,1n+n,above_open))
  +bits : Word(1n+n) = WCon{first,started}
  +prior = Bool.or(first,Nat.is_lt(0n,Cells.count(n,started)))
  +patched = Masks.reduce(False{},1n+n,combined)
  +known = Equal.trans(Bool,prior,Masks.reduce(False{},1n+n,bits),patched,pending_nonempty(n,first,started),
    Equal.cong(Word(1n+n),Bool,Masks.reduce(False{},1n+n),bits,combined,seen))
  Equal.trans(Bool,Bool.or(closed,prior),Bool.or(closed,open),total,
    Equal.cong(Bool,Bool,Bool.or(closed),prior,open,
      Equal.trans(Bool,prior,patched,open,known,Plane.codec_row_sweep_union_occupancy(higher,1n+n,above_open))),
    Equal.sym(Bool,total,Bool.or(closed,open),Plane.codec_row_sweep_split_occupancy(higher,done,1n+n,above_closed,above_open)))

def physical_step(+done: Nat,+n: Nat,+higher: Nat,+closed: Word(done),+fill: Bool,+cells: Word(n),
  +above_closed: Grid.Grid(higher,done),+above_open: Grid.Grid(higher,1n+n),+prior: Maybe<&2,History.Partial<n>>,
  seen: Started.Recorded(n,Grid.row_union(1n+n,Grid.row_words(higher,1n+n,above_open)),prior)) ->
  Laws.physical_step(done,n,higher,closed,fill,cells,above_closed,above_open,prior):
  match prior:
    case None{}: Unit{}
    case Some{History.Partial{+started,+first,_,_}}:
      +current : Word(1n+n) = WCon{fill,cells}
      +full = Masks.reduce(True{},done,closed)
      +here = Masks.reduce(False{},done,closed)
      +cells_now = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +population = Cells.count(1n+n,current)
      +above = Bool.or(Plane.occupied(higher,done,above_closed),Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      +physical_above = Plane.occupied(higher,Nat.add(done,1n+n),Plane.join_rows(higher,done,1n+n,above_closed,above_open))
      +same = higher_exact(done,n,higher,above_closed,above_open,first,started,seen)
      %Equal.sym(Nat,cells_now,population,Stats.row_count(n,fill,cells)) :
        {Free.allows_row(1n+n,_,full,here,above) == Laws.physical(done,n,higher,closed,current,above_closed,above_open) : Bool}
      %Equal.sym(Bool,above,physical_above,same) :
        {Free.allows_row(1n+n,population,full,here,_) == Laws.physical(done,n,higher,closed,current,above_closed,above_open) : Bool}
      Gate.codec_row_sweep_split_row_gate(done,1n+n,closed,current,physical_above)

def Laws.codec_row_sweep_replay_step_geometry(done,n,higher,closed,fill,cells,above_closed,above_open,context,at):
  +rows = Grid.row_words(higher,1n+n,above_open)
  physical_step(done,n,higher,closed,fill,cells,above_closed,above_open,Replay.replay(n,context,rows,1n+at),
    Started.codec_row_sweep_replay_started(n,context,rows,1n+at))

def admit_flag(+n: Nat,passes: Bool,next: History.Partial<n>) ->
  {Maybe.is_some(&2,History.Partial<n>,History.admit(n,passes,next)) == passes : Bool}:
  match passes:
    case False{}: {==}
    case True{}: {==}

def place_equal(+n: Nat,+cap: Nat,+quota: Nat,+started: Word(n),+first: Bool,+holes: Nat,+residue: Nat,
  +cells: Word(n),+fill: Bool,+full: Bool,+here: Bool,+above: Bool,+zero: Bool,+one: Bool,allowed: Bool,+geometry: Bool,
  same: {Free.allows_row(1n+n,Nat.add(Cells.count(n,cells),Free.flag(fill)),full,here,
    Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))) == geometry : Bool}) ->
  {History.place(n,cap,quota,History.Partial{started,first,holes,residue},cells,fill,Free.Row{zero,one,full,here,above},allowed) ==
    Replay.place_checked(n,Trace.Context{cap,quota,0,0,0,0},Some{History.Partial{started,first,holes,residue}},cells,fill,allowed,geometry) : Maybe<&2,History.Partial<n>>}:
  match allowed:
    case False{}: {==}
    case True{}:
      +test = Free.allows_row(1n+n,Nat.add(Cells.count(n,cells),Free.flag(fill)),full,here,
        Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started)))))
      Equal.cong(Bool,Maybe<&2,History.Partial<n>>,History.place_next(n,cap,quota,started,first,holes,residue,cells,fill),
        test,geometry,same)

def same_state(+done: Nat,+n: Nat,+higher: Nat,+closed: Word(done),+fill: Bool,+cells: Word(n),
  +above_closed: Grid.Grid(higher,done),+above_open: Grid.Grid(higher,1n+n),+zero: Bool,+one: Bool,
  +context: Trace.Context,+prior: Maybe<&2,History.Partial<n>>,
  same: Laws.physical_step(done,n,higher,closed,fill,cells,above_closed,above_open,prior)) ->
  {Replay.place(n,context,Laws.decoded_row(done,higher,closed,above_closed,zero,one),cells,fill,prior) ==
   Replay.place_checked(n,context,prior,cells,fill,Replay.allowed(Laws.decoded_row(done,higher,closed,above_closed,zero,one),fill),
     Laws.physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open)) : Maybe<&2,History.Partial<n>>}:
  match context prior:
    case _ None{}: {==}
    case Trace.Context{cap,quota,_,_,_,_} Some{History.Partial{started,first,holes,residue}}:
      +full = Masks.reduce(True{},done,closed)
      +here = Masks.reduce(False{},done,closed)
      +above = Plane.occupied(higher,done,above_closed)
      +geometry = Laws.physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open)
      place_equal(n,cap,quota,started,first,holes,residue,cells,fill,full,here,above,zero,one,
        Replay.allowed(Free.Row{zero,one,full,here,above},fill),geometry,same)

def Laws.codec_row_sweep_physical_step_equal(done,n,higher,closed,fill,cells,above_closed,above_open,zero,one,context,at):
  +prior = Replay.replay(n,context,Grid.row_words(higher,1n+n,above_open),1n+at)
  same_state(done,n,higher,closed,fill,cells,above_closed,above_open,zero,one,context,prior,
    Laws.codec_row_sweep_replay_step_geometry(done,n,higher,closed,fill,cells,above_closed,above_open,context,at))

def checked_flag(+n: Nat,+context: Trace.Context,+prior: Maybe<&2,History.Partial<n>>,+cells: Word(n),+fill: Bool,fixed: Bool,+geometry: Bool) ->
  {Maybe.is_some(&2,History.Partial<n>,Replay.place_checked(n,context,prior,cells,fill,fixed,geometry)) ==
    Laws.checks(n,Replay.hole_cap(context),prior,cells,fill,fixed,geometry) : Bool}:
  match context prior fixed:
    case _ None{} _: {==}
    case _ Some{History.Partial{_,_,_,_}} False{}: {==}
    case Trace.Context{cap,quota,_,_,_,_} Some{History.Partial{+started,+first,holes,residue}} True{}:
      +count = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = History.debit(n,started,first,holes,cells,fill)
      admit_flag(n,Bool.and(Nat.is_le(spent,cap),geometry),
        History.Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,Nat.mod(Nat.add(residue,count),1n+quota)})

def Laws.codec_row_sweep_physical_step_acceptance(done,n,higher,closed,fill,cells,above_closed,above_open,zero,one,context,at):
  +row = Laws.decoded_row(done,higher,closed,above_closed,zero,one)
  +prior = Replay.replay(n,context,Grid.row_words(higher,1n+n,above_open),1n+at)
  +fixed = Replay.allowed(row,fill)
  +geometry = Laws.physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open)
  +before = Replay.place(n,context,row,cells,fill,prior)
  +after = Replay.place_checked(n,context,prior,cells,fill,fixed,geometry)
  Equal.trans(Bool,Maybe.is_some(&2,History.Partial<n>,before),Maybe.is_some(&2,History.Partial<n>,after),
    Laws.checks(n,Replay.hole_cap(context),prior,cells,fill,fixed,geometry),
    Equal.cong(Maybe<&2,History.Partial<n>>,Bool,Maybe.is_some(&2,History.Partial<n>),before,after,
      Laws.codec_row_sweep_physical_step_equal(done,n,higher,closed,fill,cells,above_closed,above_open,zero,one,context,at)),
    checked_flag(n,context,prior,cells,fill,fixed,geometry))
