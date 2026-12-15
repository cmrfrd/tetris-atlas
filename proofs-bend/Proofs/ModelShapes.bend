import Base
import ../Tetris/Game.bend as G
import ../Tetris/Model.bend as M
import ./ModelRows.bend as MR
import ./ModelFill.bend as MF

# Per-shape facts of the model bridge (Proofs/Model.bend, fact 6).
#
# For each piece and rotation, the piece columns of `M.shape` lay in row t
# exactly the cells its row list `cells` gives for that row (`cells_same`):
#
#   T, R0     columns  Cells{1,1} Cells{0,2} Cells{1,1}     cells [1, 3]
#   row y     . X .    one cell                              1
#   row y+1   X X X    three cells                           3
#
# Each case is an induction on the landing row y; at y = 0 the rows are
# split into 0..3 and the rest. Written out by the ignored generator
# artifacts/w1/bridge2/gen/gen_shapes.py in the worker-1 worktree.

def sP(s: M.Shape) -> M.PC:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: p

def sQ(s: M.Shape) -> M.PC:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: q

def sR(s: M.Shape) -> M.PC:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: r

def sS(s: M.Shape) -> M.PC:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: t

def scells(s: M.Shape) -> +List<Nat>:
  match s:
    case M.Shape{p, q, r, t, width, height, cells}: cells


def sh0_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([2n, 2n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh0_cells(p, u)

def sh1_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, y, t) == MF.pcf([4n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh1_cells(p, u)

def sh2_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 4n}, M.Blank{}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 1n, 1n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh2_cells(p, u)

def sh3_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, y, t) == MF.pcf([2n, 2n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh3_cells(p, u)

def sh4_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{1n, 2n}, M.Cells{0n, 2n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 2n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh4_cells(p, u)

def sh5_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, y, t) == MF.pcf([2n, 2n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh5_cells(p, u)

def sh6_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 2n}, M.Cells{1n, 2n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 2n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh6_cells(p, u)

def sh7_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Blank{}, y, t) == MF.pcf([1n, 3n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh7_cells(p, u)

def sh8_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{1n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 2n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh8_cells(p, u)

def sh9_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Blank{}, y, t) == MF.pcf([3n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh9_cells(p, u)

def sh10_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 3n}, M.Cells{1n, 1n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 2n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh10_cells(p, u)

def sh11_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Cells{0n, 2n}, M.Blank{}, y, t) == MF.pcf([3n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh11_cells(p, u)

def sh12_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 3n}, M.Cells{0n, 1n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([2n, 1n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh12_cells(p, u)

def sh13_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 2n}, M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Blank{}, y, t) == MF.pcf([1n, 3n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh13_cells(p, u)

def sh14_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{2n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 1n, 2n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh14_cells(p, u)

def sh15_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 2n}, M.Cells{0n, 1n}, M.Cells{0n, 1n}, M.Blank{}, y, t) == MF.pcf([3n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh15_cells(p, u)

def sh16_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 1n}, M.Cells{0n, 3n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([2n, 1n, 1n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh16_cells(p, u)

def sh17_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{1n, 1n}, M.Cells{1n, 1n}, M.Cells{0n, 2n}, M.Blank{}, y, t) == MF.pcf([1n, 3n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh17_cells(p, u)

def sh18_cells(+y: Nat, +t: Nat) -> {MR.pcw(M.Cells{0n, 3n}, M.Cells{2n, 1n}, M.Blank{}, M.Blank{}, y, t) == MF.pcf([1n, 1n, 2n], y, t) : Nat}:
  match y t:
    case 0n 0n: {==}
    case 0n 1n: {==}
    case 0n 2n: {==}
    case 0n 3n: {==}
    case 0n 4n: {==}
    case 0n 5n+u: {==}
    case 1n+p 0n: {==}
    case 1n+p 1n+u: sh18_cells(p, u)

# ===========================================================================
# 1. Piece cells per row
# ===========================================================================

# Guarantees: for every piece, rotation, landing row y and row t, the cells the piece columns of `M.shape` lay in row t are the count its row list gives for that row (0 off the piece's rows).
# Why it matters: the board side of fact 6 counts cells by column, the row walk `M.fill` by row; this joins them.
law cells_same:
  for piece: G.Piece
  for rotation: G.Rotation
  for +y: Nat
  for +t: Nat
  {MR.pcw(sP(M.shape(piece, rotation)), sQ(M.shape(piece, rotation)), sR(M.shape(piece, rotation)), sS(M.shape(piece, rotation)), y, t) == MF.pcf(scells(M.shape(piece, rotation)), y, t) : Nat}

def cells_same(piece, rotation, y, t):
  match piece rotation:
    case G.O{} _: sh0_cells(y, t)
    case G.I{} G.R0{}: sh1_cells(y, t)
    case G.I{} G.R90{}: sh2_cells(y, t)
    case G.I{} G.R180{}: sh1_cells(y, t)
    case G.I{} G.R270{}: sh2_cells(y, t)
    case G.S{} G.R0{}: sh3_cells(y, t)
    case G.S{} G.R90{}: sh4_cells(y, t)
    case G.S{} G.R180{}: sh3_cells(y, t)
    case G.S{} G.R270{}: sh4_cells(y, t)
    case G.Z{} G.R0{}: sh5_cells(y, t)
    case G.Z{} G.R90{}: sh6_cells(y, t)
    case G.Z{} G.R180{}: sh5_cells(y, t)
    case G.Z{} G.R270{}: sh6_cells(y, t)
    case G.T{} G.R0{}: sh7_cells(y, t)
    case G.T{} G.R90{}: sh8_cells(y, t)
    case G.T{} G.R180{}: sh9_cells(y, t)
    case G.T{} G.R270{}: sh10_cells(y, t)
    case G.L{} G.R0{}: sh11_cells(y, t)
    case G.L{} G.R90{}: sh12_cells(y, t)
    case G.L{} G.R180{}: sh13_cells(y, t)
    case G.L{} G.R270{}: sh14_cells(y, t)
    case G.J{} G.R0{}: sh15_cells(y, t)
    case G.J{} G.R90{}: sh16_cells(y, t)
    case G.J{} G.R180{}: sh17_cells(y, t)
    case G.J{} G.R270{}: sh18_cells(y, t)

# Guarantees: every piece covers at most four rows.
# Why it matters: the rows a drop can fill lie below the landing row plus four.
law cells_count:
  for piece: G.Piece
  for rotation: G.Rotation
  {Nat.is_le(M.count(scells(M.shape(piece, rotation))), 4n) == True{} : Bool}

def cells_count(piece, rotation):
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
