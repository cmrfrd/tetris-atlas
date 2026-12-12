# 03. Clearing rows
import Base
import ../Tetris/Game.bend as G
import ../Tetris/ViabilityRoof.bend as V
import ../Tetris/Cells.bend as C

# Keep every column height and the total population fixed. Column 3
# moves two cells between rows 1/5 and 2/6. No claim of reachability.
def sample(fifth: Bool,sixth: Bool) -> G.Board:
  x = U32.add(64,U32.add(Bool.pick(U32,fifth,16,1),Bool.pick(U32,sixth,32,2)))
  G.Board{15,16,48,x,112,112,112,112,112,112}

def skyline() -> +List<Nat>:
  [4n,5n,6n,7n,7n,7n,7n,7n,7n,7n]

# A vertical I occupies rows 5 through 8. It can only clear row 5.
# A vertical J with its foot on the left reaches rows 6 through 8.
# It can only clear row 6. Both tests use the actual post-clear board.
def probe(b: G.Board,second: Bool) -> Bool:
  match second:
    case False{}: V.accepts(G.play(G.Turn{b,0,G.I{}},G.R90{},0n))
    case True{}: V.accepts(G.play(G.Turn{b,0,G.J{}},G.R90{},0n))

# Guarantees: the two buried-row flags vary independently on normalized
# boards with the same skyline and population.
law roof_independent_flags:
  for +x: Bool
  for +y: Bool
  {G.full_rows(sample(x,y)) == 0 : U32} &
  {V.fits(sample(x,y)) == True{} : Bool} &
  {V.roof(sample(x,y)) == skyline() : +List<Nat>} &
  {C.total(sample(x,y)) == 28n : Nat} &
  {V.unblocked(sample(x,y),4n) == x : Bool} &
  {V.unblocked(sample(x,y),5n) == y : Bool}
def roof_independent_flags(x,y):
  match x y:
    case False{} False{}: ({==},{==},{==},{==},{==},{==})
    case False{} True{}:  ({==},{==},{==},{==},{==},{==})
    case True{} False{}:  ({==},{==},{==},{==},{==},{==})
    case True{} True{}:   ({==},{==},{==},{==},{==},{==})

# Fix any one-bit decoder at this common skyline and population. Let
# i be its answer to I on code 0 and j its answer to J on code 1.
# Choose the board with the opposite pair of flags. If assigned 0 it
# contradicts the I answer. If assigned 1 it contradicts the J answer.
# Guarantees: both codes fail on a single board for every such decoder.
law roof_one_bit_fails:
  for +i: Bool
  for +j: Bool
  for +code: Bool
  {probe(sample(Bool.not(i),Bool.not(j)),code) == Bool.not(Bool.pick(Bool,code,j,i)) : Bool}
def roof_one_bit_fails(i,j,code):
  match i j code:
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}
