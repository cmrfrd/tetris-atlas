import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofBandRows.bend as Band
import ./CodecRowSweepBoardReplayLaws.bend as Laws
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepSplitStep.bend as StepProof
import ./CodecRowSweepSplitStepLaws.bend as Step
import ./CodecRowSweepTraceLaws.bend as Trace

def Laws.codec_row_sweep_board_replay(height,done,n,closed,pending,context,at,rows):
  match height closed pending:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+row,+above} Grid.Line{WCon{+fill,+cells},+higher}:
      (+here,remaining) = rows
      +prior = Replay.replay(n,context,Grid.row_words(k,1n+n,higher),1n+at)
      +physical_prior = Laws.replay_board(k,done,n,above,higher,context,1n+at)
      +native = Trace.row(context,at)
      +logical = Laws.physical_row(done,k,row,above,native)
      +fixed = Replay.allowed(native,fill)
      +logical_fixed = Replay.allowed(logical,fill)
      +test = Step.physical(done,n,k,row,WCon{fill,cells},above,higher)
      +old = Replay.place(n,context,native,cells,fill,prior)
      +new = Replay.place(n,context,logical,cells,fill,prior)
      +next = Replay.place_checked(n,context,prior,cells,fill,logical_fixed,test)
      +joined = Replay.place_checked(n,context,physical_prior,cells,fill,fixed,test)
      +within = Equal.cong(Free.Row,Bool,r => Replay.allowed(r,fill),native,logical,here)
      +sound = Step.codec_row_sweep_physical_step_equal(done,n,k,row,fill,cells,above,higher,
        Replay.allowed(native,False{}),Replay.allowed(native,True{}),context,at)
      +same = Laws.codec_row_sweep_board_replay(k,done,n,above,higher,context,1n+at,remaining)
      Equal.trans(Maybe<&2,History.Partial<n>>,old,new,joined,
        Equal.cong(Free.Row,Maybe<&2,History.Partial<n>>,r => Replay.place(n,context,r,cells,fill,prior),native,logical,here),
        Equal.trans(Maybe<&2,History.Partial<n>>,new,next,joined,sound,
          Equal.trans(Maybe<&2,History.Partial<n>>,next,Replay.place_checked(n,context,prior,cells,fill,fixed,test),joined,
            Equal.cong(Bool,Maybe<&2,History.Partial<n>>,b => Replay.place_checked(n,context,prior,cells,fill,b,test),logical_fixed,fixed,
              Equal.sym(Bool,fixed,logical_fixed,within)),
            Equal.cong(Maybe<&2,History.Partial<n>>,Maybe<&2,History.Partial<n>>,p => Replay.place_checked(n,context,p,cells,fill,fixed,test),
              prior,physical_prior,same))))

def none_with(+n: Nat,+context: Trace.Context,+cells: Word(n),+fill: Bool,+prior: Maybe<&2,History.Partial<n>>,bit: Bool) ->
  {Replay.place_checked(n,context,prior,cells,fill,bit,False{}) == None{} : Maybe<&2,History.Partial<n>>}:
  match context prior bit:
    case _ None{} _: {==}
    case _ _ False{}: {==}
    case Trace.Context{cap,quota,_,_,_,_} Some{History.Partial{+started,+first,holes,residue}} True{}:
      +spent = History.debit(n,started,first,holes,cells,fill)
      +next : History.Partial<n> = History.Partial{Word.or(n,started,cells),Bool.or(first,fill),spent,
        Nat.mod(Nat.add(residue,Nat.add(Cells.count(n,cells),Free.flag(fill))),1n+quota)}
      +paid = Nat.is_le(spent,cap)
      Equal.cong(Bool,Maybe<&2,History.Partial<n>>,ok => History.admit(n,ok,next),Bool.and(paid,False{}),False{},Band.and_false(paid))

def geometry_step(+n: Nat,+context: Trace.Context,+prior: Maybe<&2,History.Partial<n>>,+cells: Word(n),+fill: Bool,
  +bit: Bool,now: Bool,higher: Bool) ->
  {Replay.place_checked(n,context,Laws.require_geometry(n,higher,prior),cells,fill,bit,now) ==
    Laws.require_geometry(n,Bool.and(now,higher),Replay.place_checked(n,context,prior,cells,fill,bit,True{})) : Maybe<&2,History.Partial<n>>}:
  match now higher:
    case False{} False{}: {==}
    case False{} True{}: none_with(n,context,cells,fill,prior,bit)
    case True{} False{}: {==}
    case True{} True{}: {==}

def only_geometry(+height: Nat,+done: Nat,+n: Nat,closed: Grid.Grid(height,done),pending: Grid.Grid(height,1n+n),
  +context: Trace.Context,+at: Nat) ->
  {Laws.replay_board(height,done,n,closed,pending,context,at) ==
    Laws.require_geometry(n,Laws.board_geometry(height,done,n,closed,pending),Replay.replay_checks(height,n,pending,context,at)) :
      Maybe<&2,History.Partial<n>>}:
  match height closed pending:
    case 0n Unit{} Unit{}: {==}
    case 1n++k Grid.Line{+row,+above} Grid.Line{WCon{+fill,+cells},+higher}:
      +prior = Laws.replay_board(k,done,n,above,higher,context,1n+at)
      +other = Replay.replay_checks(k,n,higher,context,1n+at)
      +high = Laws.board_geometry(k,done,n,above,higher)
      +now = Step.physical(done,n,k,row,WCon{fill,cells},above,higher)
      +fixed = Replay.allowed(Trace.row(context,at),fill)
      +target = Laws.require_geometry(n,Bool.and(now,high),Replay.place_checked(n,context,other,cells,fill,fixed,True{}))
      Equal.trans(Maybe<&2,History.Partial<n>>,Replay.place_checked(n,context,prior,cells,fill,fixed,now),
        Replay.place_checked(n,context,Laws.require_geometry(n,high,other),cells,fill,fixed,now),target,
        Equal.cong(Maybe<&2,History.Partial<n>>,Maybe<&2,History.Partial<n>>,p => Replay.place_checked(n,context,p,cells,fill,fixed,now),
          prior,Laws.require_geometry(n,high,other),only_geometry(k,done,n,above,higher,context,1n+at)),
        geometry_step(n,context,other,cells,fill,fixed,now,high))

def Laws.codec_row_sweep_board_replay_geometry(height,done,n,closed,pending,context,at,rows):
  Equal.trans(Maybe<&2,History.Partial<n>>,Replay.replay(n,context,Grid.row_words(height,1n+n,pending),at),
    Laws.replay_board(height,done,n,closed,pending,context,at),
    Laws.require_geometry(n,Laws.board_geometry(height,done,n,closed,pending),Replay.replay_checks(height,n,pending,context,at)),
    Laws.codec_row_sweep_board_replay(height,done,n,closed,pending,context,at,rows),
    only_geometry(height,done,n,closed,pending,context,at))
