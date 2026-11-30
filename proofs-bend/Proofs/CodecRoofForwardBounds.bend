import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./Equality.bend as Logic
import ./CodecRoofForwardModel.bend as Forward
import ./CodecRoofStageBudget.bend as Budget
import ./CodecRoofForwardBoundsLaws.bend as Laws

def charged(+before: Upper.Cursor,column: U32,+byte: Upper.Byte) ->
  {Forward.holes(Upper.with_column(before,column,byte)) ==
    Nat.add(Forward.holes(before),Upper.byte_cost(byte)) : Nat}:
  match before byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,_,_} Upper.Byte{_,_,_}: {==}

def child_bound(+before: Upper.Cursor,+column: U32,+byte: Upper.Byte,+limit: Nat,
  current: {Nat.is_le(Forward.holes(before),limit) == True{} : Bool},
  byte_fits: {Nat.is_le(Upper.byte_cost(byte),7n) == True{} : Bool}) ->
  {Nat.is_le(Forward.holes(Upper.with_column(before,column,byte)),Nat.add(limit,7n)) == True{} : Bool}:
  +holes = Forward.holes(before)
  +cost = Upper.byte_cost(byte)
  +child = Forward.holes(Upper.with_column(before,column,byte))
  +after = Nat.add(limit,7n)
  +combined = A.le_trans(Nat.add(holes,cost),Nat.add(limit,cost),after,
    A.add_right(holes,limit,cost,current),A.add_left(limit,cost,7n,byte_fits))
  A.le_left(Nat.add(holes,cost),child,after,
    Equal.sym(Nat,child,Nat.add(holes,cost),charged(before,column,byte)),combined)

def include_bound(blocked: Bool,+child: Upper.Cursor,+tail: +List<Upper.Cursor>,+limit: Nat,
  +head: {Nat.is_le(Forward.holes(child),limit) == True{} : Bool},rest: Laws.AtMost(limit,tail)) ->
  Laws.AtMost(limit,Forward.include(blocked,child,tail)):
  match blocked:
    case True{}: rest
    case False{}: (head,rest)

def extend_bound(+mode: Forward.Columns,options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,
  +before: Upper.Cursor,+cap: Nat,+limit: Nat,
  +ready: {Nat.is_le(Forward.holes(before),limit) == True{} : Bool},+bounded: {Upper.bytes_bounded(options) == True{} : Bool}) ->
  Laws.AtMost(Nat.add(limit,7n),Forward.extend(mode,options,shapes,before,cap)):
  match options:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      +column = Forward.column(mode,head)
      +child = Upper.with_column(before,column,head)
      +gate = Frontier.possible(Upper.with_window(before,column),shapes)
      +small = Nat.is_le(Upper.byte_cost(head),7n)
      +later = Upper.bytes_bounded(rest)
      include_bound(Forward.blocked(cap,gate,child),child,Forward.extend(mode,rest,shapes,before,cap),Nat.add(limit,7n),
        child_bound(before,column,head,limit,ready,Logic.and_left(small,later,bounded)),
        extend_bound(mode,rest,shapes,before,cap,limit,ready,Logic.and_right(small,later,bounded)))

def append_bound(+limit: Nat,left: +List<Upper.Cursor>,+right: +List<Upper.Cursor>,
  first: Laws.AtMost(limit,left),last: Laws.AtMost(limit,right)) ->
  Laws.AtMost(limit,List.append(&2,Upper.Cursor,left,right)):
  match left:
    case Nil{}: last
    case Con{_,+rest}:
      (head,tail) = first
      (head,append_bound(limit,rest,right,tail,last))

def advance_bound(+mode: Forward.Columns,states: +List<Upper.Cursor>,+stage: Upper.Stage,+cap: Nat,+limit: Nat,
  +bounded: {Upper.bytes_bounded(Upper.head_options([stage])) == True{} : Bool},ready: Laws.AtMost(limit,states)) ->
  Laws.AtMost(Nat.add(limit,7n),Forward.advance(mode,states,stage,cap)):
  match states stage:
    case Nil{} _: Unit{}
    case Con{+head,+rest} Upper.Stage{+bytes,+shapes}:
      (first,last) = ready
      append_bound(Nat.add(limit,7n),Forward.extend(mode,bytes,shapes,head,cap),Forward.advance(mode,rest,stage,cap),
        extend_bound(mode,bytes,shapes,head,cap,limit,first,bounded),
        advance_bound(mode,rest,stage,cap,limit,bounded,last))

def weaken(+before: Nat,+after: Nat,states: +List<Upper.Cursor>,
  +fits: {Nat.is_le(before,after) == True{} : Bool},ready: Laws.AtMost(before,states)) ->
  Laws.AtMost(after,states):
  match states:
    case Nil{}: Unit{}
    case Con{+head,+rest}:
      (first,last) = ready
      (A.le_trans(Forward.holes(head),before,after,first,fits),weaken(before,after,rest,fits,last))

def Laws.codec_roof_forward_hole_bound(mode,stages,states,cap,before,ready,bounded,room):
  match stages:
    case Nil{}:
      weaken(before,70n,states,
        A.le_left(Nat.add(before,0n),before,70n,A.add_zero(before),room),ready)
    case Con{Upper.Stage{+bytes,+shapes},+tail}:
      (small,later) = bounded
      +stage : Upper.Stage = Upper.Stage{bytes,shapes}
      +after = Nat.add(before,7n)
      Laws.codec_roof_forward_hole_bound(mode,tail,Forward.advance(mode,states,stage,cap),cap,after,
        advance_bound(mode,states,stage,cap,before,small,ready),later,Budget.after_charge(before,stage,tail,room))
