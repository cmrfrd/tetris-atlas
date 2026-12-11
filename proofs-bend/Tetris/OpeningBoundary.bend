import Base
import ./Game.bend as G

# Exhausted-bag states reached by the five-lane opening.
def z_first() -> G.State:
  G.State{G.Board{15,6,7,2,1,1,1,1,7,1},0}

def t_first() -> G.State:
  G.State{G.Board{6,15,7,2,1,1,1,1,7,1},0}

# Both targets include their exhausted bag masks.
def states() -> +List<G.State>:
  [z_first(),t_first()]
