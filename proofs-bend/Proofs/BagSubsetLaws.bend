import Base
import ../Tetris/Game.bend as G

# 19. Choice across horizons

def present(mask: U32, piece: G.Piece) -> Bool:
  U32.is_ne(U32.and(mask, G.piece_mask(piece)), 0)

def consume(mask: U32, piece: G.Piece) -> U32:
  U32.and(mask, U32.not(G.piece_mask(piece)))

def Included(small: U32, large: U32) -> Data:
  {U32.and(small, large) == small : U32}

# Guarantees: before refill any selected draw from a submask is accepted by the supermask, and consuming that piece preserves inclusion.
law bag_subset_draw:
  for +board: G.Board
  for +small: U32
  for +large: U32
  for +piece: G.Piece
  for +subset: Included(small, large)
  for +selected: {present(small, piece) == True{} : Bool}
  {G.draw(G.State{board, small}, piece) == Some{G.Turn{board, consume(small, piece), piece}} : Maybe<&2, G.Turn>} &
  {G.draw(G.State{board, large}, piece) == Some{G.Turn{board, consume(large, piece), piece}} : Maybe<&2, G.Turn>} &
  Included(consume(small, piece), consume(large, piece))

# The proof object explicitly ends before the next refill. Both masks
# consume the same revealed labels during this finite prefix.
def BeforeRefill(+mask: U32, pieces: +List<G.Piece>) -> Data:
  match pieces:
    case Nil{}: Unit
    case Con{+piece, rest}: Sigma<&2, &2, {present(mask, piece) == True{} : Bool},
      _ => BeforeRefill(consume(mask, piece), rest)>

# Guarantees: every finite pre-refill reveal prefix of the subbag is also legal in the larger bag.
law bag_subset_prefix:
  for +pieces: +List<G.Piece>
  for +small: U32
  for +large: U32
  for +subset: Included(small, large)
  for legal: BeforeRefill(small, pieces)
  BeforeRefill(large, pieces)

# Guarantees: an allowed draw from a smaller nonempty bag is a legal draw from the larger bag.
law bag_subset_available:
  for +small: U32
  for +large: U32
  for +piece: G.Piece
  for +subset: Included(small, large)
  for selected: {present(small, piece) == True{} : Bool}
  {present(large, piece) == True{} : Bool}
