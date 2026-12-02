import Base
import ./CodecRoofGridLaws.bend as Grid
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepTraceLaws.bend as Trace

# 340. Replay and length of the recorded row words

def allowed(r: Free.Row,fill: Bool) -> Bool:
  match r fill:
    case Free.Row{zero,_,_,_,_} False{}: zero
    case Free.Row{_,one,_,_,_} True{}: one

def place(+n: Nat,context: Trace.Context,+r: Free.Row,+cells: Word(n),+fill: Bool,
  prior: Maybe<&2,History.Partial<n>>) -> Maybe<&2,History.Partial<n>>:
  match context prior:
    case _ None{}: None{}
    case Trace.Context{cap,modulus_tail,_,_,_,_} Some{partial}:
      History.place(n,cap,modulus_tail,partial,cells,fill,r,allowed(r,fill))

def replay(+n: Nat,+context: Trace.Context,reverse: +List<Word(1n+n)>,+at: Nat) -> Maybe<&2,History.Partial<n>>:
  match reverse:
    case Nil{}: Some{History.Partial{Word.zero(n),False{},0n,0n}}
    case Con{WCon{fill,cells},prior}:
      place(n,context,Trace.row(context,at),cells,fill,replay(n,context,prior,1n+at))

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

def replay_checks(height: Nat,+n: Nat,pending: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat) -> Maybe<&2,History.Partial<n>>:
  match height pending:
    case 0n Unit{}: Some{History.Partial{Word.zero(n),False{},0n,0n}}
    case 1n+k Grid.Line{WCon{+fill,cells},higher}:
      place_checked(n,context,replay_checks(k,n,higher,context,1n+at),cells,fill,allowed(Trace.row(context,at),fill),True{})

def fixed_cells(height: Nat,+n: Nat,rows: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat) -> Bool:
  match height rows:
    case 0n Unit{}: True{}
    case 1n+k Grid.Line{WCon{fill,_},above}:
      Bool.and(allowed(Trace.row(context,at),fill),fixed_cells(k,n,above,context,1n+at))

def Valid(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,entry: Trace.Trace<n>) -> Data:
  Trace.Trace{+reverse,partial} = entry
  Sigma<&2,&2,{replay(n,context,reverse,at) == Some{partial} : Maybe<&2,History.Partial<n>>},
    _ => {List.length(&2,Word(1n+n),reverse) == depth : Nat}>

def Verified(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,entries: +List<Trace.Trace<n>>) -> Data:
  match entries:
    case Nil{}: Unit
    case Con{head,tail}: Sigma<&2,&2,Valid(n,context,at,depth,head),_ => Verified(n,context,at,depth,tail)>

# Guarantees: every retained trace has exactly the supplied number of full-width physical rows and replays to its saved state.
# Why it matters: every counted occurrence already carries the rows needed to interpret it as one complete board word.
law codec_row_sweep_seeded_traces_replay:
  for +n: Nat
  for +rows: Nat
  for +context: Trace.Context
  Verified(n,context,0n,rows,Trace.run(rows,n,context,Trace.initial(n)))
