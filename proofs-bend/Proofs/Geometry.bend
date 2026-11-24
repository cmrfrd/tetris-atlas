import Base
import ../Tetris/Game.bend as Game
import ../Tetris/Geometry.bend as Geometry

# Reusable form of the original public geometry law, with the same case proof.
def exact(+piece: Game.Piece, +rotation: Game.Rotation) ->
  {Geometry.decode(Game.shape(piece, rotation)) == Geometry.raw(Geometry.diagram(piece, rotation)) : Geometry.RawShape}:
  match piece rotation:
    case Game.O{} Game.R0{}: {==}
    case Game.O{} Game.R90{}: {==}
    case Game.O{} Game.R180{}: {==}
    case Game.O{} Game.R270{}: {==}
    case Game.I{} Game.R0{}: {==}
    case Game.I{} Game.R90{}: {==}
    case Game.I{} Game.R180{}: {==}
    case Game.I{} Game.R270{}: {==}
    case Game.S{} Game.R0{}: {==}
    case Game.S{} Game.R90{}: {==}
    case Game.S{} Game.R180{}: {==}
    case Game.S{} Game.R270{}: {==}
    case Game.Z{} Game.R0{}: {==}
    case Game.Z{} Game.R90{}: {==}
    case Game.Z{} Game.R180{}: {==}
    case Game.Z{} Game.R270{}: {==}
    case Game.T{} Game.R0{}: {==}
    case Game.T{} Game.R90{}: {==}
    case Game.T{} Game.R180{}: {==}
    case Game.T{} Game.R270{}: {==}
    case Game.L{} Game.R0{}: {==}
    case Game.L{} Game.R90{}: {==}
    case Game.L{} Game.R180{}: {==}
    case Game.L{} Game.R270{}: {==}
    case Game.J{} Game.R0{}: {==}
    case Game.J{} Game.R90{}: {==}
    case Game.J{} Game.R180{}: {==}
    case Game.J{} Game.R270{}: {==}

# One finite catalog check establishes these independent observations together.
def Catalog(+piece: Game.Piece, +rotation: Game.Rotation) -> Type:
  {Geometry.cells(Game.shape(piece, rotation)) == 4n : Nat} &
  {Geometry.offsets_valid(Game.shape(piece, rotation)) == True{} : Bool} &
  {Geometry.width_valid(Game.shape(piece, rotation)) == True{} : Bool} &
  {Geometry.checkerboard_counts(Game.shape(piece, rotation)) == Geometry.expected_checkerboard(piece, rotation) : Nat & Nat}

def catalog(+piece: Game.Piece, +rotation: Game.Rotation) -> Catalog(piece, rotation):
  match piece rotation:
    case Game.O{} _: ({==}, {==}, {==}, {==})
    case Game.I{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.I{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.I{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.I{} Game.R270{}: ({==}, {==}, {==}, {==})
    case Game.S{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.S{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.S{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.S{} Game.R270{}: ({==}, {==}, {==}, {==})
    case Game.Z{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.Z{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.Z{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.Z{} Game.R270{}: ({==}, {==}, {==}, {==})
    case Game.T{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.T{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.T{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.T{} Game.R270{}: ({==}, {==}, {==}, {==})
    case Game.L{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.L{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.L{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.L{} Game.R270{}: ({==}, {==}, {==}, {==})
    case Game.J{} Game.R0{}: ({==}, {==}, {==}, {==})
    case Game.J{} Game.R90{}: ({==}, {==}, {==}, {==})
    case Game.J{} Game.R180{}: ({==}, {==}, {==}, {==})
    case Game.J{} Game.R270{}: ({==}, {==}, {==}, {==})

def cells(-piece: Game.Piece, -rotation: Game.Rotation, facts: Catalog(piece, rotation)) ->
  {Geometry.cells(Game.shape(piece, rotation)) == 4n : Nat}:
  (cells, offsets, width, colors) = facts
  cells

def offsets(-piece: Game.Piece, -rotation: Game.Rotation, facts: Catalog(piece, rotation)) ->
  {Geometry.offsets_valid(Game.shape(piece, rotation)) == True{} : Bool}:
  (cells, offsets, width, colors) = facts
  offsets

def width(-piece: Game.Piece, -rotation: Game.Rotation, facts: Catalog(piece, rotation)) ->
  {Geometry.width_valid(Game.shape(piece, rotation)) == True{} : Bool}:
  (cells, offsets, width, colors) = facts
  width

def colors(-piece: Game.Piece, -rotation: Game.Rotation, facts: Catalog(piece, rotation)) ->
  {Geometry.checkerboard_counts(Game.shape(piece, rotation)) == Geometry.expected_checkerboard(piece, rotation) : Nat & Nat}:
  (cells, offsets, width, colors) = facts
  colors
