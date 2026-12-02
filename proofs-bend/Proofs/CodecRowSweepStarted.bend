import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepLabelsLaws.bend as Labels
import ./CodecRowSweepReplay.bend as ReplayProof
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepStartedLaws.bend as Laws

def after_admit(+n: Nat,passes: Bool,+started: Word(n),+first: Bool,holes: Nat,residue: Nat) ->
  Laws.Recorded(n,WCon{first,started},History.admit(n,passes,History.Partial{started,first,holes,residue})):
  match passes:
    case False{}: Unit{}
    case True{}: {==}

def history_started(+n: Nat,+cap: Nat,+quota: Nat,+started: Word(n),+first: Bool,+holes: Nat,+residue: Nat,
  +cells: Word(n),+fill: Bool,row: Free.Row,allowed: Bool) ->
  Laws.Recorded(n,Word.or(1n+n,WCon{first,started},WCon{fill,cells}),
    History.place(n,cap,quota,History.Partial{started,first,holes,residue},cells,fill,row,allowed)):
  match row allowed:
    case _ False{}: Unit{}
    case Free.Row{_,_,full,here,above} True{}:
      +occupied = Nat.add(Cells.count(n,cells),Free.flag(fill))
      +spent = Nat.add(Nat.add(holes,Labels.dropped(n,started,cells)),Free.flag(Bool.and(first,Bool.not(fill))))
      +previous = Bool.or(above,Bool.or(first,Nat.is_lt(0n,Cells.count(n,started))))
      +passes = Bool.and(Nat.is_le(spent,cap),Free.allows_row(1n+n,occupied,full,here,previous))
      after_admit(n,passes,Word.or(n,started,cells),Bool.or(first,fill),spent,
        Nat.mod(Nat.add(residue,occupied),1n+quota))

def step_started(+n: Nat,+context: Trace.Context,+row: Free.Row,+cells: Word(n),+fill: Bool,
  +expected: Word(1n+n),+prior: Maybe<&2,History.Partial<n>>,known: Laws.Recorded(n,expected,prior)) ->
  Laws.Recorded(n,Word.or(1n+n,expected,WCon{fill,cells}),Replay.place(n,context,row,cells,fill,prior)):
  match context prior:
    case _ None{}: Unit{}
    case Trace.Context{+cap,+quota,_,_,_,_} Some{History.Partial{+started,+first,+holes,+residue}}:
      +chosen : Word(1n+n) = WCon{fill,cells}
      +actual : Word(1n+n) = WCon{first,started}
      +allowed = Replay.allowed(row,fill)
      +result = History.place(n,cap,quota,History.Partial{started,first,holes,residue},cells,fill,row,allowed)
      +updated = Equal.cong(Word(1n+n),Word(1n+n),w => Word.or(1n+n,w,chosen),actual,expected,known)
      %updated : Laws.Recorded(n,_,result)
      history_started(n,cap,quota,started,first,holes,residue,cells,fill,row,allowed)

def Laws.codec_row_sweep_replay_started(n,context,reverse,at):
  match reverse:
    case Nil{}: {==}
    case Con{WCon{+fill,+cells},+prior}:
      step_started(n,context,Trace.row(context,at),cells,fill,Laws.row_union(1n+n,prior),Replay.replay(n,context,prior,1n+at),
        Laws.codec_row_sweep_replay_started(n,context,prior,1n+at))
