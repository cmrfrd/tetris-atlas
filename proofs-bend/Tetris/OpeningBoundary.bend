import Base
import ./Game.bend as G
import ./Policy.bend as P

# Exhausted-bag states reached by the five-lane opening.
def z_first() -> G.State:
  G.State{G.Board{15,6,7,2,1,1,1,1,7,1},0}

def t_first() -> G.State:
  G.State{G.Board{6,15,7,2,1,1,1,1,7,1},0}

# Both targets include their exhausted bag masks.
def states() -> +List<G.State>:
  [z_first(),t_first()]

# The five lanes from left to right hold Z/T, I, S, O, and L/J.
# The two shared lanes observe only which partner has already been drawn.
def remaining(mask: U32, piece: G.Piece) -> Bool:
  U32.is_ne(U32.and(mask,G.piece_mask(piece)),0)

def move(piece: G.Piece, bag: U32) -> P.AtlasMove:
  match piece:
    case G.O{}: P.AtlasMove{G.R0{},5n}
    case G.I{}: P.AtlasMove{G.R90{},2n}
    case G.S{}: P.AtlasMove{G.R90{},3n}
    case G.Z{}: P.AtlasMove{G.R90{},0n}
    case G.T{}:
      P.AtlasMove{Bool.pick(G.Rotation,remaining(bag,G.Z{}),G.R90{},G.R270{}),0n}
    case G.L{}:
      Bool.pick(P.AtlasMove,remaining(bag,G.J{}),P.AtlasMove{G.R0{},7n},P.AtlasMove{G.R90{},8n})
    case G.J{}:
      P.AtlasMove{Bool.pick(G.Rotation,remaining(bag,G.L{}),G.R0{},G.R90{}),7n}

def choose(ctx: Unit, turn: G.Turn) -> P.AtlasMove:
  G.Turn{board,bag,piece} = turn
  move(piece,bag)
