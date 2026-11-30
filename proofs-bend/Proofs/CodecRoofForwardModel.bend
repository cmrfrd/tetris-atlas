import Base
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofGroups.bend as Groups

def holes(cursor: Upper.Cursor) -> Nat:
  Upper.Cursor{_,_,_,_,holes,_} = cursor
  holes

type Columns is Data:
  Physical{}
  Representatives{count: Nat}

def column(mode: Columns,byte: Upper.Byte) -> U32:
  match mode:
    case Physical{}: Upper.physical(byte)
    case Representatives{count}: Groups.representative_at(count,byte)

def blocked(+limit: Nat,gate: Bool,child: Upper.Cursor) -> Bool:
  Bool.or(gate,Bool.not(Nat.is_le(holes(child),limit)))

def include(blocked: Bool,child: Upper.Cursor,tail: +List<Upper.Cursor>) -> +List<Upper.Cursor>:
  match blocked:
    case True{}: tail
    case False{}: Con{child,tail}

def extend(+mode: Columns,options: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+before: Upper.Cursor,+limit: Nat) -> +List<Upper.Cursor>:
  match options:
    case Nil{}: []
    case Con{+byte,rest}:
      +lane = column(mode,byte)
      +child = Upper.with_column(before,lane,byte)
      +gate = Frontier.possible(Upper.with_window(before,lane),shapes)
      include(blocked(limit,gate,child),child,extend(mode,rest,shapes,before,limit))

def advance(+mode: Columns,states: +List<Upper.Cursor>,+stage: Upper.Stage,+limit: Nat) -> +List<Upper.Cursor>:
  match states stage:
    case Nil{} _: []
    case Con{first,rest} Upper.Stage{+bytes,+shapes}:
      List.append(&2,Upper.Cursor,extend(mode,bytes,shapes,first,limit),advance(mode,rest,stage,limit))

def forward(+mode: Columns,schedule: +List<Upper.Stage>,states: +List<Upper.Cursor>,+limit: Nat) -> +List<Upper.Cursor>:
  match schedule:
    case Nil{}: states
    case Con{stage,rest}: forward(mode,rest,advance(mode,states,stage,limit),limit)
