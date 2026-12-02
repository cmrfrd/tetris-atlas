import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepRowGateLaws.bend as Gate
import ./CodecRowSweepRowPlaneLaws.bend as Plane
import ./CodecRowSweepSplitStepLaws.bend as Step
import ./CodecRowSweepTraceLaws.bend as Trace

# 354. Complete replay against the joined physical board

def physical_row(+done: Nat,+higher: Nat,row: Word(done),above: Grid.Grid(higher,done),+actual: Free.Row) -> Free.Row:
  Step.decoded_row(done,higher,row,above,Replay.allowed(actual,False{}),Replay.allowed(actual,True{}))

def Aligned(height: Nat,+done: Nat,closed: Grid.Grid(height,done),+context: Trace.Context,+at: Nat) -> Data:
  match height closed:
    case 0n Unit{}: Unit
    case 1n++k Grid.Line{row,+above}:
      +native = Trace.row(context,at)
      Sigma<&2,&2,{native == physical_row(done,k,row,above,native) : Free.Row},
        _ => Aligned(k,done,above,context,1n+at)>

def replay_board(height: Nat,+done: Nat,+n: Nat,closed: Grid.Grid(height,done),pending: Grid.Grid(height,1n+n),
  +context: Trace.Context,+at: Nat) -> Maybe<&2,History.Partial<n>>:
  match height closed pending:
    case 0n Unit{} Unit{}: Some{History.Partial{Word.zero(n),False{},0n,0n}}
    case 1n++k Grid.Line{row,+above} Grid.Line{WCon{+fill,+cells},+higher}:
      +prior = replay_board(k,done,n,above,higher,context,1n+at)
      Step.place_checked(n,context,prior,cells,fill,Replay.allowed(Trace.row(context,at),fill),
        Step.physical(done,n,k,row,WCon{fill,cells},above,higher))

# Guarantees: the entire native replay has the exact same result when each row geometry test uses the joined physical board.
# Why it matters: the proof composes row geometry over any height and keeps all fixed-cell, residue and hole budget behavior.
law codec_row_sweep_board_replay:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +context: Trace.Context
  for +at: Nat
  for rows: Aligned(height,done,closed,context,at)
  {Replay.replay(n,context,Grid.row_words(height,1n+n,pending),at) ==
    replay_board(height,done,n,closed,pending,context,at) : Maybe<&2,History.Partial<n>>}

def replay_checks(height: Nat,+n: Nat,pending: Grid.Grid(height,1n+n),+context: Trace.Context,+at: Nat) -> Maybe<&2,History.Partial<n>>:
  match height pending:
    case 0n Unit{}: Some{History.Partial{Word.zero(n),False{},0n,0n}}
    case 1n+k Grid.Line{WCon{+fill,cells},higher}:
      Step.place_checked(n,context,replay_checks(k,n,higher,context,1n+at),cells,fill,Replay.allowed(Trace.row(context,at),fill),True{})

def require_geometry(-n: Nat,passes: Bool,result: Maybe<&2,History.Partial<n>>) -> Maybe<&2,History.Partial<n>>:
  Bool.pick(Maybe<&2,History.Partial<n>>,passes,result,None{})

def board_geometry(+height: Nat,+done: Nat,+n: Nat,closed: Grid.Grid(height,done),pending: Grid.Grid(height,1n+n)) -> Bool:
  Gate.scan(height,Nat.add(done,1n+n),Plane.join_rows(height,done,1n+n,closed,pending))

# Guarantees: replay equals the fixed-bit and debit replay gated by the whole-board catalog row predicate.
# Why it matters: the geometry check composes across all rows and preserves the exact saved state on success.
law codec_row_sweep_board_replay_geometry:
  for +height: Nat
  for +done: Nat
  for +n: Nat
  for +closed: Grid.Grid(height,done)
  for +pending: Grid.Grid(height,1n+n)
  for +context: Trace.Context
  for +at: Nat
  for rows: Aligned(height,done,closed,context,at)
  {Replay.replay(n,context,Grid.row_words(height,1n+n,pending),at) ==
    require_geometry(n,board_geometry(height,done,n,closed,pending),replay_checks(height,n,pending,context,at)) : Maybe<&2,History.Partial<n>>}
