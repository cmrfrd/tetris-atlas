import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardLaws.bend as Backward
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofTerminalObservation.bend as Bin

# 168. Backward scores and forward enumeration of labeled words

def bit(cells: Nat) -> Bool:
  Nat.is_eq(Nat.mod(cells,2n),1n)

def parity(cursor: Upper.Cursor) -> Bool:
  Upper.Cursor{_,_,_,_,_,cells} = cursor
  bit(cells)

def code(~mode: Forward.Columns,+query: Bin.Bin,+stages: +List<Upper.Stage>,+cursor: Upper.Cursor) -> Nat:
  Backward.score(~Merge.key,~Forward.column(mode),stages)(query,Merge.key(cursor),Forward.holes(cursor),parity(cursor))

def at(~mode: Forward.Columns,+query: Bin.Bin,stages: +List<Upper.Stage>,+cursor: Upper.Cursor) -> Nat:
  match stages:
    case Nil{}:
      Bool.pick(Nat,Nat.is_le(Forward.holes(cursor),Backward.cap(query)),code(~mode,query,[],cursor),0n)
    case Con{_,_}: code(~mode,query,stages,cursor)

def selected(+query: Bin.Bin,+cursor: Upper.Cursor) -> Nat:
  Bin.Bin{cap,border,holes,odd} = query
  Bin.indicator(Upper.terminal(cursor,cap,border),Nat.is_eq(Forward.holes(cursor),holes),odd,parity(cursor))

def sum(~value: @+cursor: Upper.Cursor -> Nat,states: +List<Upper.Cursor>) -> Nat:
  match states:
    case Nil{}: 0n
    case Con{+head,tail}: Nat.add(value(head),sum(~value,tail))

# Guarantees: the guarded score of a full cursor on an empty suffix is exactly its terminal contribution to the requested bin.
# Why it matters: the final geometry test and separate coefficient label compose to the original cursor's decision.
law codec_roof_cursor_terminal_score:
  for ~mode: Forward.Columns
  for +query: Bin.Bin
  for +cursor: Upper.Cursor
  {at(~mode,query,[],cursor) == selected(query,cursor) : Nat}

# Guarantees: a full column score adds the suffix scores for every admitted successor in the forward expansion.
# Why it matters: the compressed score preserves every original byte's multiplicity and label update.
law codec_roof_backward_forward_step:
  for ~mode: Forward.Columns
  for +query: Bin.Bin
  for +stage: Upper.Stage
  for +tail: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  {sum(~at(~mode,query,Con{stage,tail}),states) ==
    sum(~at(~mode,query,tail),Forward.advance(mode,states,stage,Backward.cap(query))) : Nat}

# Guarantees: the backward score equals the forward terminal sum for the exact selected hole/parity label.
# Why it matters: the proof removes the order of summation as a source of differences between the two counters.
law codec_roof_backward_forward_exact:
  for ~mode: Forward.Columns
  for +query: Bin.Bin
  for +stages: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  {sum(~at(~mode,query,stages),states) ==
    sum(~selected(query),Forward.forward(mode,stages,states,Backward.cap(query))) : Nat}
