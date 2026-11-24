import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Return.bend as Return
import ../Tetris/ReturnDag.bend as Dag
import ../Tetris/SharedReturnGraph.bend as Shared
import ./ReturnDag.bend as Fixtures

def roots() -> +List<Shared.Root>:
  [Shared.Root{Game.State{Game.empty(), 3}, 3n, 2n},
   Shared.Root{Game.State{Game.Board{0,0,0,0,0,0,0,0,3,3}, 2}, 1n, 1n}]

law shared_check_accepts_two_roots:
  {Shared.check(Fixtures.two_pieces(), roots(), Return.Boundary{2n}) == True{} : Bool}
def shared_check_accepts_two_roots():
  {==}

law shared_check_rejects_wrong_rank:
  {Shared.check_roots([Shared.Root{Game.State{Game.empty(), 3}, 3n, 1n}], Fixtures.two_pieces()) == False{} : Bool}
def shared_check_rejects_wrong_rank():
  {==}

law shared_prefix_covers_the_selected_block:
  {(Shared.check_prefix(1n, Fixtures.two_pieces(), Return.Boundary{2n}),
    Dag.check(Shared.suffix(1n, Fixtures.two_pieces()), Return.Boundary{2n})) ==
    (True{}, True{}) : Bool & Bool}
def shared_prefix_covers_the_selected_block():
  {==}

law shared_prefix_rejects_an_oversized_block:
  {Shared.check_prefix(4n, Fixtures.two_pieces(), Return.Boundary{2n}) == False{} : Bool}
def shared_prefix_rejects_an_oversized_block():
  {==}
