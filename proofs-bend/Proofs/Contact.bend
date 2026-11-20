import Base
import ../Tetris/Game.bend as G
import ../Rules/Placement.bend as P
import ../Rules/Contact.bend as C
import ./ContactColumns.bend as Columns
import ./Shift.bend as Shift
import ./Limits.bend as Limits
import ./Arithmetic.bend as A

def lift_min(+a: Nat, +b: Nat, choice: Either<&2, &2, {Nat.min(a, b) == a : Nat}, {Nat.min(a, b) == b : Nat}>) ->
  Either<&2, &2, {Nat.min(1n+a, 1n+b) == 1n+a : Nat}, {Nat.min(1n+a, 1n+b) == 1n+b : Nat}>:
  match choice:
    case Inl{equal}: Inl{Equal.cong(Nat, Nat, value => 1n+value, Nat.min(a, b), a, equal)}
    case Inr{equal}: Inr{Equal.cong(Nat, Nat, value => 1n+value, Nat.min(a, b), b, equal)}

def min_two(+a: Nat, +b: Nat) -> Either<&2, &2, {Nat.min(a, b) == a : Nat}, {Nat.min(a, b) == b : Nat}>:
  match a b:
    case 0n k: Inl{{==}}
    case 1n+p 0n: Inr{{==}}
    case 1n+p 1n+q: lift_min(p, q, min_two(p, q))

def four(+a: Nat, +b: Nat, +c: Nat, +d: Nat,
  outer: Either<&2, &2, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == Nat.min(a, b) : Nat}, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == Nat.min(c, d) : Nat}>,
  first: Either<&2, &2, {Nat.min(a, b) == a : Nat}, {Nat.min(a, b) == b : Nat}>,
  second: Either<&2, &2, {Nat.min(c, d) == c : Nat}, {Nat.min(c, d) == d : Nat}>) ->
  Either<&2, &2, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == a : Nat},
    Either<&2, &2, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == b : Nat},
      Either<&2, &2, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == c : Nat}, {Nat.min(Nat.min(a, b), Nat.min(c, d)) == d : Nat}>>>:
  match outer:
    case Inl{outer_equal}:
      match first:
        case Inl{equal}: Inl{Equal.trans(Nat, Nat.min(Nat.min(a, b), Nat.min(c, d)), Nat.min(a, b), a, outer_equal, equal)}
        case Inr{equal}: Inr{Inl{Equal.trans(Nat, Nat.min(Nat.min(a, b), Nat.min(c, d)), Nat.min(a, b), b, outer_equal, equal)}}
    case Inr{outer_equal}:
      match second:
        case Inl{equal}: Inr{Inr{Inl{Equal.trans(Nat, Nat.min(Nat.min(a, b), Nat.min(c, d)), Nat.min(c, d), c, outer_equal, equal)}}}
        case Inr{equal}: Inr{Inr{Inr{Equal.trans(Nat, Nat.min(Nat.min(a, b), Nat.min(c, d)), Nat.min(c, d), d, outer_equal, equal)}}}

def limiting(+window: G.Window4, +shape: G.Shape) -> C.Limiting(window, shape, P.landing_shift(window, shape)):
  match window shape:
    case G.Window4{a, b, c, d} G.Shape{p, q, r, s, width}:
      +da = G.distance(p, a)
      +db = G.distance(q, b)
      +dc = G.distance(r, c)
      +dd = G.distance(s, d)
      four(da, db, dc, dd, min_two(Nat.min(da, db), Nat.min(dc, dd)), min_two(da, db), min_two(dc, dd))

def transported(+old: U32, +packed: U32, +shift: Nat,
  equal: {shift == G.distance(packed, old) : Nat}, contact: C.Column(old, packed, G.distance(packed, old))) -> C.Column(old, packed, shift):
  %Equal.sym(Nat, shift, G.distance(packed, old), equal) : C.Column(old, packed, _)
  contact

def inactive(+old: U32, +shift: Nat, equal: {shift == G.distance(0, old) : Nat}, upper: {Nat.is_le(shift, 31n) == True{} : Bool}) -> C.Column(old, 0, shift):
  Empty.absurd(C.Column(old, 0, shift), A.false_true(A.le_left(shift, 32n, 31n, equal, upper)))

def catalog_upper(+piece: G.Piece, +rotation: G.Rotation) -> {Nat.is_le(P.empty_shift(G.shape(piece, rotation)), 31n) == True{} : Bool}:
  match piece rotation:
    case G.O{} _: {==}
    case G.I{} G.R0{}: {==}
    case G.I{} G.R90{}: {==}
    case G.I{} G.R180{}: {==}
    case G.I{} G.R270{}: {==}
    case G.S{} G.R0{}: {==}
    case G.S{} G.R90{}: {==}
    case G.S{} G.R180{}: {==}
    case G.S{} G.R270{}: {==}
    case G.Z{} G.R0{}: {==}
    case G.Z{} G.R90{}: {==}
    case G.Z{} G.R180{}: {==}
    case G.Z{} G.R270{}: {==}
    case G.T{} G.R0{}: {==}
    case G.T{} G.R90{}: {==}
    case G.T{} G.R180{}: {==}
    case G.T{} G.R270{}: {==}
    case G.L{} G.R0{}: {==}
    case G.L{} G.R90{}: {==}
    case G.L{} G.R180{}: {==}
    case G.L{} G.R270{}: {==}
    case G.J{} G.R0{}: {==}
    case G.J{} G.R90{}: {==}
    case G.J{} G.R180{}: {==}
    case G.J{} G.R270{}: {==}

def at_window(+window: G.Window4, +piece: G.Piece, +rotation: G.Rotation, heights: P.WindowHeights(window),
  +upper: {Nat.is_le(P.landing_shift(window, G.shape(piece, rotation)), 31n) == True{} : Bool},
  limit: C.Limiting(window, G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation)))) ->
  C.DropStop(window, G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation))):
  match window piece rotation:
    case G.Window4{+a, +b, +c, +d} G.O{} _:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_1100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.I{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{transported(d, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(d, hd))}}}
    case G.Window4{+a, +b, +c, +d} G.I{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1111(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, Columns.col_1111(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{inactive(b, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.I{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{transported(d, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1000(), G.col_1000(), 4n}), equal, Columns.col_1000(d, hd))}}}
    case G.Window4{+a, +b, +c, +d} G.I{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1111(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, Columns.col_1111(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{inactive(b, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1111(), 0, 0, 0, 1n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.S{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_0100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.S{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, Columns.col_1100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, Columns.col_0110(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.S{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_0100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_1000(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.S{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, Columns.col_1100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, Columns.col_0110(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0110(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_0110(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_0100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.Z{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_0110(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0110(), G.col_1100(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.T{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1100(), G.col_1000(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.T{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_0100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_1110(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.T{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_1100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_1100(), G.col_0100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.T{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0100(), 0, 0, 2n}), equal, Columns.col_1110(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0100(), 0, 0, 2n}), equal, Columns.col_0100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0100(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0100(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.L{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_0100(), G.col_1100(), 0, 3n}), equal, Columns.col_0100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_0100(), G.col_1100(), 0, 3n}), equal, Columns.col_0100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_0100(), G.col_1100(), 0, 3n}), equal, Columns.col_1100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0100(), G.col_0100(), G.col_1100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.L{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0010(), 0, 0, 2n}), equal, Columns.col_1110(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0010(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0010(), 0, 0, 2n}), equal, Columns.col_0010(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0010(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_0010(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.L{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1000(), G.col_1000(), 0, 3n}), equal, Columns.col_1100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1000(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1000(), G.col_1000(), 0, 3n}), equal, Columns.col_1000(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_1000(), G.col_1000(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.L{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_1110(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.J{} G.R0{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0100(), G.col_0100(), 0, 3n}), equal, Columns.col_1100(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_0100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0100(), G.col_0100(), 0, 3n}), equal, Columns.col_0100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1100(), G.col_0100(), G.col_0100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.J{} G.R90{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_0010(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0010(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_0010(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0010(), G.col_1110(), 0, 0, 2n}), equal, Columns.col_1110(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0010(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_0010(), G.col_1110(), 0, 0, 2n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.J{} G.R180{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1100(), 0, 3n}), equal, Columns.col_1000(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1100(), 0, 3n}), equal, Columns.col_1000(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{transported(c, G.col_1100(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1100(), 0, 3n}), equal, Columns.col_1100(c, hc))}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1000(), G.col_1000(), G.col_1100(), 0, 3n}), equal, upper)}}}
    case G.Window4{+a, +b, +c, +d} G.J{} G.R270{}:
      (ha, hb, hc, hd) = heights
      match limit:
        case Inl{equal}: Inl{transported(a, G.col_1110(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_1000(), 0, 0, 2n}), equal, Columns.col_1110(a, ha))}
        case Inr{Inl{equal}}: Inr{Inl{transported(b, G.col_1000(), P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_1000(), 0, 0, 2n}), equal, Columns.col_1000(b, hb))}}
        case Inr{Inr{Inl{equal}}}: Inr{Inr{Inl{inactive(c, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_1000(), 0, 0, 2n}), equal, upper)}}}
        case Inr{Inr{Inr{equal}}}: Inr{Inr{Inr{inactive(d, P.landing_shift(G.Window4{a, b, c, d}, G.Shape{G.col_1110(), G.col_1000(), 0, 0, 2n}), equal, upper)}}}

def window(+window: G.Window4, +piece: G.Piece, +rotation: G.Rotation, heights: P.WindowHeights(window)) ->
  C.DropStop(window, G.shape(piece, rotation), P.landing_shift(window, G.shape(piece, rotation))):
  at_window(window, piece, rotation, heights,
    A.le_trans(P.landing_shift(window, G.shape(piece, rotation)), P.empty_shift(G.shape(piece, rotation)), 31n,
      Shift.upper(window, G.shape(piece, rotation)), catalog_upper(piece, rotation)),
    limiting(window, G.shape(piece, rotation)))

def actual(+board: G.Board, +piece: G.Piece, +rotation: G.Rotation, +column: Nat, live: {G.is_lost(board) == False{} : Bool}) ->
  C.DropStop(G.read_window(column, board), G.shape(piece, rotation), P.landing_shift(G.read_window(column, board), G.shape(piece, rotation))):
  window(G.read_window(column, board), piece, rotation, Limits.window_of_live(column, board, live))
