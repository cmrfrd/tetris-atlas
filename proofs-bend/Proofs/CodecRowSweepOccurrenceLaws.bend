import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay

# 341. Exact occurrences of replayed board row words

def only(+n: Nat,word: Word(n)) -> Board.Table<n>:
  match n word:
    case 0n WNil{}: Board.leaf(True{})
    case 1n+k WCon{False{},tail}: Board.fork(k,only(k,tail),Residual.rejected(k))
    case 1n+k WCon{True{},tail}: Board.fork(k,Residual.rejected(k),only(k,tail))

def same_word(+n: Nat,wanted: Word(n),actual: Word(n)) -> Bool:
  Board.accepted(n,only(n,wanted),actual)

def same_rows(+n: Nat,wanted: +List<Word(1n+n)>,actual: +List<Word(1n+n)>) -> Bool:
  match wanted actual:
    case Nil{} Nil{}: True{}
    case Con{a,prior} Con{b,rest}: Bool.and(same_word(1n+n,a,b),same_rows(n,prior,rest))
    case _ _: False{}

def copies(+n: Nat,+wanted: +List<Word(1n+n)>,entries: +List<Trace.Trace<n>>) -> Nat:
  match entries:
    case Nil{}: 0n
    case Con{Trace.Trace{rows,_},tail}: Nat.add(Free.flag(same_rows(n,wanted,rows)),copies(n,wanted,tail))

def success(-n: Nat,result: Maybe<&2,History.Partial<n>>) -> Nat:
  match result:
    case None{}: 0n
    case Some{_}: 1n

# Guarantees: a full sequence of row words occurs once in the seeded sweep exactly when it replays successfully, and otherwise occurs zero times.
# Why it matters: the count now has exact board-word multiplicity even when distinct words have identical final states.
law codec_row_sweep_replay_occurrences:
  for +n: Nat
  for +rows: Nat
  for +context: Trace.Context
  for +wanted: +List<Word(1n+n)>
  for sized: {List.length(&2,Word(1n+n),wanted) == rows : Nat}
  {copies(n,wanted,Trace.run(rows,n,context,Trace.initial(n))) == success(n,Replay.replay(n,context,wanted,0n)) : Nat}
