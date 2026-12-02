import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepProjectionLaws.bend as Projection
import ./CodecRowSweepAcceptanceLaws.bend as Accept
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecRowSweepWordsLaws.bend as Layout

# 343. Exact catalog-order occurrences of the residue-filtered sweep

def admits(-n: Nat,need: Nat,result: Maybe<&2,History.Partial<n>>) -> Bool:
  match result:
    case None{}: False{}
    case Some{partial}: Nat.is_eq(Accept.residue(n,partial),need)

def keep(-n: Nat,word: Word(n),head: Bool,tail: +List<Word(n)>) -> +List<Word(n)>:
  match head:
    case False{}: tail
    case True{}: Con{word,tail}

def encoded(+rows: Nat,+n: Nat,+need: Nat,population: +List<Trace.Trace<n>>) -> +List<Word(Nat.mul(1n+n,rows))>:
  match population:
    case Nil{}: []
    case Con{Trace.Trace{reverse,partial},tail}:
      keep(Nat.mul(1n+n,rows),Layout.encode(rows,1n+n,reverse),admits(n,need,Some{partial}),
        encoded(rows,n,need,tail))

def accepted(+rows: Nat,+n: Nat,context: Trace.Context,need: Nat,word: Word(Nat.mul(1n+n,rows))) -> Bool:
  admits(n,need,Replay.replay(n,context,Layout.decode(rows,1n+n,word),0n))

# Guarantees: the encoded population contains each board word once if its replay succeeds with the requested residue, and zero times otherwise.
# Why it matters: the generic prefix-count theorem can consume the row sweep directly once the replay predicate is identified with catalog acceptance.
law codec_row_sweep_encoded_occurrences:
  for +rows: Nat
  for +n: Nat
  for +context: Trace.Context
  for +need: Nat
  for +word: Word(Nat.mul(1n+n,rows))
  {Words.copies(Nat.mul(1n+n,rows),word,encoded(rows,n,need,Trace.run(rows,n,context,Trace.initial(n)))) ==
    Free.flag(accepted(rows,n,context,need,word)) : Nat}

# Guarantees: the length of the residue-filtered catalog-word population is the physical row-sweep tally.
# Why it matters: the tracked count can be transported into the reference bit-prefix tree using the encoded occurrences.
law codec_row_sweep_encoded_length:
  for +rows: Nat
  for +n: Nat
  for +cap: Nat
  for +modulus_tail: Nat
  for +need: Nat
  for +ones: U32
  for +zeros: U32
  for +common: U32
  for +occupied: U32
  for need_ok: {Nat.is_le(need,modulus_tail) == True{} : Bool}
  -context : Trace.Context = Trace.Context{cap,modulus_tail,ones,zeros,common,occupied}
  {Projection.physical_tally(rows,n,cap,modulus_tail,need,ones,zeros,common,occupied) ==
    List.length(&2,Word(Nat.mul(1n+n,rows)),encoded(rows,n,need,Trace.run(rows,n,context,Trace.initial(n)))) : Nat}
