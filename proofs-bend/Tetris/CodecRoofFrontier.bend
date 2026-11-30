# Solve an origin as soon as its four-column window is known. The plan uses
# the original roof filter's canonical move lists, including wall clipping.
import Base
import ./Cells.bend as Cells
import ./CodecReachability.bend as Scan
import ./CodecRoof.bend as Roof
import ./Game.bend as Game
import ./Policy.bend as Policy
import ./Predecessor.bend as Moves

def include(inside: Bool, shape: Game.Shape, tail: +List<Game.Shape>) -> +List<Game.Shape>:
  match inside:
    case False{}: tail
    case True{}: Con{shape, tail}

def moves(+origin: Nat, +piece: Game.Piece, options: +List<Policy.AtlasMove>) -> +List<Game.Shape>:
  match options:
    case Nil{}: []
    case Con{Policy.AtlasMove{rotation, column}, tail}:
      include(Nat.is_eq(column, origin), Game.shape(piece, rotation), moves(origin, piece, tail))

def pieces(+origin: Nat, options: +List<Game.Piece>) -> +List<Game.Shape>:
  match options:
    case Nil{}: []
    case Con{+piece, tail}:
      List.append(&2, Game.Shape, moves(origin, piece, Moves.actions(piece)), pieces(origin, tail))

def plan(origin: Nat) -> +List<Game.Shape>:
  pieces(origin, Game.pieces())

def possible(+window: Game.Window4, shapes: +List<Game.Shape>) -> Bool:
  Scan.any(~Game.Shape, ~Game.Window4, ~Roof.candidate, window, shapes)

def origins() -> +List<Nat>:
  [0n, 1n, 2n, 3n, 4n, 5n, 6n, 7n, 8n, 9n]

type CatalogView is Data:
  View{board: Game.Board, pieces: +List<Game.Piece>}

def at_origin(+view: CatalogView, +origin: Nat) -> Bool:
  View{board, catalog} = view
  possible(Game.read_window(origin, board), pieces(origin, catalog))

def transpose(+board: Game.Board, catalog: +List<Game.Piece>) -> Bool:
  Scan.any(~Nat, ~CatalogView, ~at_origin, View{board, catalog}, origins())

def transposed(board: Game.Board) -> Bool:
  transpose(board, Game.pieces())

type Border is Data:
  Border{seven: +List<Game.Shape>, eight: +List<Game.Shape>, nine: +List<Game.Shape>}

type Plan is Data:
  Plan{layers: +List<+List<Game.Shape>>, border: Border}

def assemble(+catalog: +List<Game.Piece>) -> Plan:
  Plan{[[], [], [], pieces(0n, catalog), pieces(1n, catalog), pieces(2n, catalog), pieces(3n, catalog),
    pieces(4n, catalog), pieces(5n, catalog), pieces(6n, catalog)],
    Border{pieces(7n, catalog), pieces(8n, catalog), pieces(9n, catalog)}}

def compile() -> Plan:
  assemble(Game.pieces())

def roll(window: Game.Window4, column: U32) -> Game.Window4:
  Game.Window4{_, b, c, d} = window
  Game.Window4{b, c, d, column}

def right(+window: Game.Window4) -> Game.Window4:
  roll(window, 0)

def wall(+window: Game.Window4, border: Border) -> Bool:
  Border{a, b, c} = border
  +next = right(window)
  +last = right(next)
  List.any.if(unit => List.any.if(unit => List.any.if(unit => False{}, possible(right(last), c)),
    possible(last, b)), possible(next, a))

def word(lanes: +List<U32>, +window: Game.Window4, plans: +List<+List<Game.Shape>>, border: Border) -> Bool:
  match lanes plans:
    case Nil{} _: wall(window, border)
    case Con{head, tail} Con{checked, later}:
      +next = roll(window, head)
      List.any.if(unit => word(tail, next, later, border), possible(next, checked))
    case _ Nil{}: False{}

def with_plan(board: Game.Board, plan: Plan) -> Bool:
  Plan{layers, border} = plan
  word(Cells.columns(board), Game.Window4{0, 0, 0, 0}, layers, border)

def rolling(board: Game.Board) -> Bool:
  with_plan(board, compile())

type RunState is Data:
  Leading{}
  FirstRun{}
  Gap{}
  Separated{}

def mark(state: RunState, filled: Bool) -> RunState:
  match state filled:
    case Leading{} True{}: FirstRun{}
    case FirstRun{} False{}: Gap{}
    case Gap{} True{}: Separated{}
    case _ _: state

def separated(state: RunState) -> Bool:
  match state:
    case Separated{}: True{}
    case _: False{}

def ceiling(bits: +List<Bool>, state: RunState) -> Bool:
  match bits:
    case Nil{}: separated(state)
    case Con{bit, tail}: ceiling(tail, mark(state, bit))
