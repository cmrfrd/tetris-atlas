import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeHistoryLaws.bend as History
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepTraceLaws.bend as Trace

# 384. Single-path replay through the untracked row scan

type Status is Data:
  Rejected{}
  Leading{}
  Started{residue: Nat}

def leading(status: Status) -> Bool:
  match status:
    case Leading{}: True{}
    case _: False{}

def started_mass(status: Status) -> Nat:
  match status:
    case Started{_}: 1n
    case _: 0n

def mass(status: Status) -> Nat:
  match status:
    case Rejected{}: 0n
    case _: 1n

def residue(status: Status) -> Nat:
  match status:
    case Started{residue}: residue
    case _: 0n

def keep_zero(+n: Nat,row: Free.Row,word: Word(1n+n)) -> Bool:
  Bool.and(Free.may_be_empty(row),Match.same_word(1n+n,word,Word.zero(1n+n)))

def step(prior: Status,started: Bool,keep: Bool,residue: Nat) -> Status:
  match prior:
    case Rejected{}: Rejected{}
    case Leading{}: Bool.pick(Status,started,Started{residue},Bool.pick(Status,keep,Leading{},Rejected{}))
    case Started{_}: Bool.pick(Status,started,Started{residue},Rejected{})

def row_step(+n: Nat,quota: Nat,+row: Free.Row,+fill: Bool,+cells: Word(n),+prior: Status) -> Status:
  +word : Word(1n+n) = WCon{fill,cells}
  step(prior,Copies.started_test(n,row,fill,cells),keep_zero(n,row,word),
    Nat.mod(Nat.add(residue(prior),Cells.count(1n+n,word)),1n+quota))

def replay(+n: Nat,+radix: Residue.Radix,+context: Trace.Context,wanted: History.Layout(n),+at: Nat) -> Status:
  match wanted:
    case Nil{}: Leading{}
    case Con{WCon{+fill,+cells},prior}:
      row_step(n,Residue.quota(radix),Trace.row(context,at),fill,cells,replay(n,radix,context,prior,1n+at))

def located(+n: Nat,+depth: Nat,+wanted: History.Layout(n),+status: Status,population: History.Population<n>) -> Data:
  History.Population{+flag,bins} = population
  Sigma<&2,&2,{Copies.leading_match(n,depth,flag,0n,wanted) == leading(status) : Bool},_ =>
    Copies.OneSource(n,wanted,bins,residue(status),started_mass(status))>

# Guarantees: advancing the explicit history population places the wanted layout at the residue and phase of its single physical replay.
# Why it matters: checking the row gates along one path suffices to know that the extension occurs once or is absent.
law codec_free_replay_step_location:
  for +n: Nat
  for +depth: Nat
  for +radix: Residue.Radix
  for +options: Free.Row
  for +fill: Bool
  for +cells: Word(n)
  for +prior: History.Layout(n)
  for +status: Status
  for +population: History.Population<n>
  for valid: {Nat.is_le(residue(status),Residue.quota(radix)) == True{} : Bool}
  for exact: located(n,depth,prior,status,population)
  -word : Word(1n+n) = WCon{fill,cells}
  -next = row_step(n,Residue.quota(radix),options,fill,cells,status)
  located(n,1n+depth,Con{word,prior},next,History.advance(n,depth,radix,options,population))

def initial(-n: Nat) -> History.Population<n>:
  History.Population{True{},Free.Bins{[],[],[],[]}}

# Guarantees: at a valid output residue, a complete physical layout occurs exactly once if its single-row replay accepts it there.
# Why it matters: the unrestricted native count can be compared to catalog membership word by word.
law codec_free_replay_occurrences:
  for +n: Nat
  for +rows: Nat
  for +radix: Residue.Radix
  for +context: Trace.Context
  for +wanted: History.Layout(n)
  for +need: Nat
  for sized: {List.length(&2,Word(1n+n),wanted) == rows : Nat}
  for supported: {Nat.is_le(need,Residue.quota(radix)) == True{} : Bool}
  -population = History.run(n,rows,0n,radix,context,initial(n))
  -outcome = replay(n,radix,context,wanted,0n)
  {Copies.copies(n,wanted,History.readout(n,rows,need,population)) ==
    Bool.pick(Nat,Nat.is_eq(need,residue(outcome)),mass(outcome),0n) : Nat}
