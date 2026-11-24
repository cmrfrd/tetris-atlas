import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnCursor.bend as Cursor
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/ReturnGraphBank.bend as Bank
import ./ReturnDag.bend as Fixtures

def first_start() -> Game.State:
  Game.State{Game.empty(), 1}

def after_o() -> Game.Board:
  Game.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}

def first_target() -> Game.State:
  Game.State{after_o(), 0}

def second_graph() -> +List<Dag.DagNode>:
  [Dag.DagNode{1n, 1n, first_target(), Dag.DagEdge{2n, 0n},
    Fixtures.absent(), Fixtures.absent(), Fixtures.absent(), Fixtures.absent(), Fixtures.absent(), Fixtures.absent()}]

def first() -> Bank.Program:
  Bank.Program{first_start(), Fixtures.one_piece(), 1n, 1n}

def second() -> Bank.Program:
  Bank.Program{first_target(), second_graph(), 1n, 1n}

law graph_bank_accepts_entry_to_exact_state:
  {Dag.accepts(Fixtures.one_piece(), Return.Atlas{Bank.starts([second()])}, 1n, first_start(), 1n) == True{} : Bool}
def graph_bank_accepts_entry_to_exact_state():
  {==}

law graph_bank_uses_next_program:
  {Bank.run([Game.O{}, Game.O{}], [second()], Cursor.find(Fixtures.one_piece(), 1n)) == True{} : Bool}
def graph_bank_uses_next_program():
  {==}

law graph_bank_refuses_wrong_restart_bag:
  {Bank.lookup([second()], Game.State{after_o(), 127}) == None{} : Maybe<&2, Cursor.Cursor>}
def graph_bank_refuses_wrong_restart_bag():
  {==}

law graph_bank_rejects_a_missing_destination:
  {Bank.closed([first()]) == False{} : Bool}
def graph_bank_rejects_a_missing_destination():
  {==}
