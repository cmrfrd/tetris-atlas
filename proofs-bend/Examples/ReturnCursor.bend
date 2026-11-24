import Base
import ../Tetris/Game.bend as Game
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnCursor.bend as Cursor
import ./ReturnDag.bend as Fixtures

def step(found: Maybe<&2, Cursor.Cursor>, piece: Game.Piece) -> Cursor.Step:
  match found:
    case None{}: Cursor.Failed{}
    case Some{cursor}: Cursor.advance(cursor, piece)

def next_rank(result: Cursor.Step) -> Nat:
  match result:
    case Cursor.Advanced{state, cursor}: Dag.rank(Cursor.node(cursor))
    case _: 0n

def replay(result: Cursor.Step, piece: Game.Piece) -> Cursor.Step:
  match result:
    case Cursor.Advanced{state, cursor}: Cursor.advance(cursor, piece)
    case _: Cursor.Failed{}

law cursor_advances_to_an_older_node:
  {next_rank(step(Cursor.find(Fixtures.two_pieces(), 3n), Game.O{})) == 1n : Nat}
def cursor_advances_to_an_older_node():
  {==}

law cursor_checks_the_actual_final_board:
  {replay(step(Cursor.find(Fixtures.two_pieces(), 3n), Game.O{}), Game.I{}) ==
    Cursor.Reached{Game.State{Game.Board{0, 0, 0, 0, 1, 1, 1, 1, 3, 3}, 0}} : Cursor.Step}
def cursor_checks_the_actual_final_board():
  {==}

law cursor_can_refuse_an_absent_draw:
  {step(Cursor.find(Fixtures.one_piece(), 1n), Game.I{}) == Cursor.Unavailable{} : Cursor.Step}
def cursor_can_refuse_an_absent_draw():
  {==}

law cursor_does_not_substitute_a_missing_row:
  {Cursor.find(Fixtures.two_pieces(), 4n) == None{} : Maybe<&2, Cursor.Cursor>}
def cursor_does_not_substitute_a_missing_row():
  {==}
