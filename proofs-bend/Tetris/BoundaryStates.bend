import Base
import ./Game.bend as G

# The exhausted-bag state of each board, in list order.
def boundary_states(boards: +List<G.Board>) -> +List<G.State>:
  match boards:
    case Nil{}: []
    case Con{board, rest}: Con{G.State{board, 0}, boundary_states(rest)}
