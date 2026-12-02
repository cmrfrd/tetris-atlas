import Base
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepTraceLaws.bend as Trace

# 350. Occupied columns in a physical replay

def Recorded(+n: Nat,+expected: Word(1n+n),result: Maybe<&2,History.Partial<n>>) -> Data:
  match result:
    case None{}: Unit
    case Some{History.Partial{started,first,_,_}}: {WCon{first,started} == expected : Word(1n+n)}

# Guarantees: a successful replay's started flags are the columnwise union of all rows it consumed.
# Why it matters: at the next row these flags summarize the exact higher cells, including the distinguished partial column used by the hole debit.
law codec_row_sweep_replay_started:
  for +n: Nat
  for +context: Trace.Context
  for +reverse: +List<Word(1n+n)>
  for +at: Nat
  Recorded(n,Grid.row_union(1n+n,reverse),Replay.replay(n,context,reverse,at))
