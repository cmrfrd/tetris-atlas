# Independent coordinate description: four cells, bounding box, quarter turns.
# This module never reads the packed shape catalog to construct a diagram.
import Base
import ../Tetris/Game.bend as G

type Point is Data:
  Pt{x: Nat, y: Nat}

type Diagram is Data:
  Diagram{a: Point, b: Point, c: Point, d: Point, width: Nat, height: Nat}

type RawShape is Data:
  RawShape{a: U32, b: U32, c: U32, d: U32, width: Nat}

# Coordinates start at the bottom-left of each tight bounding box.
def spawn(piece: G.Piece) -> Diagram:
  match piece:
    case G.O{}: Diagram{Pt{0n, 0n}, Pt{1n, 0n}, Pt{0n, 1n}, Pt{1n, 1n}, 2n, 2n}
    case G.I{}: Diagram{Pt{0n, 0n}, Pt{1n, 0n}, Pt{2n, 0n}, Pt{3n, 0n}, 4n, 1n}
    case G.S{}: Diagram{Pt{0n, 0n}, Pt{1n, 0n}, Pt{1n, 1n}, Pt{2n, 1n}, 3n, 2n}
    case G.Z{}: Diagram{Pt{1n, 0n}, Pt{2n, 0n}, Pt{0n, 1n}, Pt{1n, 1n}, 3n, 2n}
    case G.T{}: Diagram{Pt{1n, 0n}, Pt{0n, 1n}, Pt{1n, 1n}, Pt{2n, 1n}, 3n, 2n}
    case G.L{}: Diagram{Pt{0n, 0n}, Pt{1n, 0n}, Pt{2n, 0n}, Pt{2n, 1n}, 3n, 2n}
    case G.J{}: Diagram{Pt{0n, 0n}, Pt{1n, 0n}, Pt{2n, 0n}, Pt{0n, 1n}, 3n, 2n}

def turn_point(width: Nat, point: Point) -> Point:
  Pt{x, y} = point
  Pt{y, Nat.sub(Nat.sub(width, 1n), x)}

def clockwise(diagram: Diagram) -> Diagram:
  Diagram{a, b, c, d, +width, height} = diagram
  Diagram{turn_point(width, a), turn_point(width, b), turn_point(width, c),
          turn_point(width, d), height, width}

def turns(rotation: G.Rotation, diagram: Diagram) -> Diagram:
  match rotation:
    case G.R0{}: diagram
    case G.R90{}: clockwise(diagram)
    case G.R180{}: clockwise(clockwise(diagram))
    case G.R270{}: clockwise(clockwise(clockwise(diagram)))

# Rust's current J catalog labels odd turns opposite to geometric clockwise.
def j_label(rotation: G.Rotation) -> G.Rotation:
  match rotation:
    case G.R0{}: G.R0{}
    case G.R90{}: G.R270{}
    case G.R180{}: G.R180{}
    case G.R270{}: G.R90{}

def diagram(piece: G.Piece, rotation: G.Rotation) -> Diagram:
  match piece:
    case G.J{}: turns(j_label(rotation), spawn(G.J{}))
    case p: turns(rotation, spawn(p))

def choose_bit(bit: U32, same_column: Bool) -> U32:
  match same_column:
    case False{}: 0
    case True{}: bit

def point_column(column: Nat, height: Nat, point: Point) -> U32:
  Pt{x, y} = point
  choose_bit(U32.shln(1, Nat.add(Nat.sub(4n, height), y)), Nat.is_eq(column, x))

def column(+index: Nat, diagram: Diagram) -> U32:
  Diagram{a, b, c, d, width, +height} = diagram
  U32.or(U32.or(point_column(index, height, a), point_column(index, height, b)),
         U32.or(point_column(index, height, c), point_column(index, height, d)))

def width(diagram: Diagram) -> Nat:
  Diagram{a, b, c, d, width, height} = diagram
  width

def raw(+diagram: Diagram) -> RawShape:
  RawShape{column(0n, diagram), column(1n, diagram), column(2n, diagram),
           column(3n, diagram), width(diagram)}

def decode(shape: G.Shape) -> RawShape:
  G.Shape{a, b, c, d, width} = shape
  RawShape{G.nibble(a), G.nibble(b), G.nibble(c), G.nibble(d), width}

# A 4-by-4 local coloring with even x+y in the first component.
def masked_count(sprite_column: U32, color_mask: U32) -> Nat:
  U32.popcount(U32.and(G.nibble(sprite_column), color_mask))

def checkerboard_color(shape: G.Shape, +even_col: U32, +odd_col: U32) -> Nat:
  G.Shape{a, b, c, d, width} = shape
  Nat.add(Nat.add(masked_count(a, even_col), masked_count(b, odd_col)),
          Nat.add(masked_count(c, even_col), masked_count(d, odd_col)))

def checkerboard_counts(+shape: G.Shape) -> Nat & Nat:
  (checkerboard_color(shape, 5, 10), checkerboard_color(shape, 10, 5))

def expected_checkerboard(piece: G.Piece, rotation: G.Rotation) -> Nat & Nat:
  match piece:
    case G.T{}:
      match rotation:
        case G.R0{}: (1n, 3n)
        case G.R90{}: (3n, 1n)
        case G.R180{}: (3n, 1n)
        case G.R270{}: (1n, 3n)
    case _: (2n, 2n)
