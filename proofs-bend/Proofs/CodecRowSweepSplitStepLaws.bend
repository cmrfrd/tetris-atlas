import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecPrefix.bend as Prefix
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRowMasksLaws.bend as Masks
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepTraceLaws.bend as Trace

# 353. Full-board geometry for one replay step

def physical(+done: Nat,+n: Nat,+higher: Nat,closed: Word(done),open: Word(1n+n),
  above_closed: Grid.Grid(higher,done),above_open: Grid.Grid(higher,1n+n)) -> Bool:
  +width = Nat.add(done,1n+n)
  Free.allows_row(width,Cells.count(width,Prefix.join(done,1n+n,closed,open)),True{},False{},
    Plane.occupied(higher,width,Plane.join_rows(higher,done,1n+n,above_closed,above_open)))

def physical_step(+done: Nat,+n: Nat,+higher: Nat,+closed: Word(done),+fill: Bool,+cells: Word(n),
  +above_closed: Grid.Grid(higher,done),+above_open: Grid.Grid(higher,1n+n),prior: Maybe<&2,History.Partial<n>>) -> Data:
  match prior:
    case None{}: Unit
    case Some{History.Partial{started,first,_,_}}:
      {Free.allows_row(1n+n,Nat.add(Cells.count(n,cells),Free.flag(fill)),
        Masks.reduce(True{},done,closed),Masks.reduce(False{},done,closed),
        Bool.or(Plane.occupied(higher,done,above_closed),Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))) ==
       physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open) : Bool}

# Guarantees: after replaying the higher pending rows, the row test in the next sweep step agrees with the full physical board's row test.
# Why it matters: given the physical completed-column flags, replay can use exactly the catalog's full-row and internal-gap condition.
law codec_row_sweep_replay_step_geometry:
  for +done: Nat
  for +n: Nat
  for +higher: Nat
  for +closed: Word(done)
  for +fill: Bool
  for +cells: Word(n)
  for +above_closed: Grid.Grid(higher,done)
  for +above_open: Grid.Grid(higher,1n+n)
  for +context: Trace.Context
  for +at: Nat
  physical_step(done,n,higher,closed,fill,cells,above_closed,above_open,
    Replay.replay(n,context,Grid.row_words(higher,1n+n,above_open),1n+at))

def checks(+n: Nat,cap: Nat,prior: Maybe<&2,History.Partial<n>>,cells: Word(n),fill: Bool,fixed: Bool,geometry: Bool) -> Bool:
  match prior:
    case None{}: False{}
    case Some{History.Partial{started,first,holes,_}}:
      Bool.and(fixed,Bool.and(Nat.is_le(History.debit(n,started,first,holes,cells,fill),cap),geometry))

def decoded_row(+done: Nat,+higher: Nat,+closed: Word(done),+above: Grid.Grid(higher,done),zero: Bool,one: Bool) -> Free.Row:
  Free.Row{zero,one,Masks.reduce(True{},done,closed),Masks.reduce(False{},done,closed),Plane.occupied(higher,done,above)}

def hole_cap(context: Trace.Context) -> Nat:
  Trace.Context{cap,_,_,_,_,_} = context
  cap

def place_live(+n: Nat,context: Trace.Context,prior: History.Partial<n>,cells: Word(n),fill: Bool,
  fixed: Bool,geometry: Bool) -> Maybe<&2,History.Partial<n>>:
  match context prior:
    case Trace.Context{cap,quota,_,_,_,_} History.Partial{started,first,holes,residue}:
      Bool.pick(Maybe<&2,History.Partial<n>>,fixed,History.place_next(n,cap,quota,started,first,holes,residue,cells,fill,geometry),None{})

def place_checked(+n: Nat,context: Trace.Context,prior: Maybe<&2,History.Partial<n>>,cells: Word(n),fill: Bool,
  fixed: Bool,geometry: Bool) -> Maybe<&2,History.Partial<n>>:
  match prior:
    case None{}: None{}
    case Some{partial}: place_live(n,context,partial,cells,fill,fixed,geometry)

# Guarantees: substituting the full board's row geometry preserves the replay step's exact saved result.
# Why it matters: exact equality can compose through subsequent rows, including holes, residue, and rejection.
law codec_row_sweep_physical_step_equal:
  for +done: Nat
  for +n: Nat
  for +higher: Nat
  for +closed: Word(done)
  for +fill: Bool
  for +cells: Word(n)
  for +above_closed: Grid.Grid(higher,done)
  for +above_open: Grid.Grid(higher,1n+n)
  for +zero: Bool
  for +one: Bool
  for +context: Trace.Context
  for +at: Nat
  -row = decoded_row(done,higher,closed,above_closed,zero,one)
  -prior = Replay.replay(n,context,Grid.row_words(higher,1n+n,above_open),1n+at)
  {Replay.place(n,context,row,cells,fill,prior) ==
    place_checked(n,context,prior,cells,fill,Replay.allowed(row,fill),
      physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open)) : Maybe<&2,History.Partial<n>>}

# Guarantees: the actual replay step succeeds exactly when its prefix bit and debit pass and the joined physical row passes the catalog row rule.
# Why it matters: the geometry obligation can be replaced by the whole-board predicate without changing rejection or cutoff behavior.
law codec_row_sweep_physical_step_acceptance:
  for +done: Nat
  for +n: Nat
  for +higher: Nat
  for +closed: Word(done)
  for +fill: Bool
  for +cells: Word(n)
  for +above_closed: Grid.Grid(higher,done)
  for +above_open: Grid.Grid(higher,1n+n)
  for +zero: Bool
  for +one: Bool
  for +context: Trace.Context
  for +at: Nat
  -row = decoded_row(done,higher,closed,above_closed,zero,one)
  -prior = Replay.replay(n,context,Grid.row_words(higher,1n+n,above_open),1n+at)
  {Maybe.is_some(&2,History.Partial<n>,Replay.place(n,context,row,cells,fill,prior)) ==
    checks(n,hole_cap(context),prior,cells,fill,Replay.allowed(row,fill),physical(done,n,higher,closed,WCon{fill,cells},above_closed,above_open)) : Bool}
