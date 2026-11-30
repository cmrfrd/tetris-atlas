import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofBackwardModel.bend as Model
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofTerminalBin.bend as Bin

# 168. Backward scores and forward enumeration of labeled words

def bit(cells: Nat) -> Bool:
  Nat.is_eq(Nat.mod(cells,2n),1n)

def parity(cursor: Upper.Cursor) -> Bool:
  Upper.Cursor{_,_,_,_,_,cells} = cursor
  bit(cells)

def code(+mode: Forward.Columns,+query: Bin.Bin,+stages: +List<Upper.Stage>,+cursor: Upper.Cursor) -> Nat:
  Model.score(~Forward.Columns,~Merge.key,~Forward.column,mode,stages)(query,Merge.key(cursor),Forward.holes(cursor),parity(cursor))

def at(+mode: Forward.Columns,+query: Bin.Bin,stages: +List<Upper.Stage>,+cursor: Upper.Cursor) -> Nat:
  match stages:
    case Nil{}:
      Bool.pick(Nat,Nat.is_le(Forward.holes(cursor),Bin.cap(query)),code(mode,query,[],cursor),0n)
    case Con{_,_}: code(mode,query,stages,cursor)

def selected(+query: Bin.Bin,+cursor: Upper.Cursor) -> Nat:
  Bin.Bin{cap,border,holes,odd} = query
  Bin.indicator(Upper.terminal(cursor,cap,border),Nat.is_eq(Forward.holes(cursor),holes),odd,parity(cursor))

type View is Data:
  Pending{stages: +List<Upper.Stage>}
  Terminal{}

def value(+mode: Forward.Columns,+query: Bin.Bin,view: View,+cursor: Upper.Cursor) -> Nat:
  match view:
    case Pending{stages}: at(mode,query,stages,cursor)
    case Terminal{}: selected(query,cursor)

def sum(+mode: Forward.Columns,+query: Bin.Bin,+view: View,states: +List<Upper.Cursor>) -> Nat:
  match states:
    case Nil{}: 0n
    case Con{+head,tail}: Nat.add(value(mode,query,view,head),sum(mode,query,view,tail))

# Guarantees: the guarded score of a full cursor on an empty suffix is exactly its terminal contribution to the requested bin.
# Why it matters: the final geometry test and separate coefficient label compose to the original cursor's decision.
law codec_roof_cursor_terminal_score:
  for +mode: Forward.Columns
  for +query: Bin.Bin
  for +cursor: Upper.Cursor
  {at(mode,query,[],cursor) == selected(query,cursor) : Nat}

# Guarantees: a full column score adds the suffix scores for every admitted successor in the forward expansion.
# Why it matters: the compressed score preserves every original byte's multiplicity and label update.
law codec_roof_backward_forward_step:
  for +mode: Forward.Columns
  for +query: Bin.Bin
  for +stage: Upper.Stage
  for +tail: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  {sum(mode,query,Pending{Con{stage,tail}},states) ==
    sum(mode,query,Pending{tail},Forward.advance(mode,states,stage,Bin.cap(query))) : Nat}

# Guarantees: the backward score equals the forward terminal sum for the exact selected hole/parity label.
# Why it matters: the proof removes the order of summation as a source of differences between the two counters.
law codec_roof_backward_forward_exact:
  for +mode: Forward.Columns
  for +query: Bin.Bin
  for +stages: +List<Upper.Stage>
  for +states: +List<Upper.Cursor>
  {sum(mode,query,Pending{stages},states) ==
    sum(mode,query,Terminal{},Forward.forward(mode,stages,states,Bin.cap(query))) : Nat}

# Guarantees: from the empty history, the production representative score equals the exact-label terminal sum.
# Why it matters: the production selector uses the same exact count as the forward enumeration for every schedule.
law codec_roof_backward_representatives_exact:
  for +query: Bin.Bin
  for +stages: +List<Upper.Stage>
  {Model.score(~Forward.Columns,~Merge.key,~Forward.column,Forward.Representatives{33n},stages)(query,Merge.key(Upper.initial()),0n,False{}) ==
    sum(Forward.Representatives{33n},query,Terminal{},
      Forward.forward(Forward.Representatives{33n},stages,[Upper.initial()],Bin.cap(query))) : Nat}

# Guarantees: the scheduler's representative and the direct 33-shift selector give the same column for every original byte.
# Why it matters: this supplies the callback-agreement premise for the production count.
law codec_roof_backward_native_selector:
  for byte: Upper.Byte
  {Groups.representative(byte) == Forward.column(Forward.Representatives{33n},byte) : U32}
