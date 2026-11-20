import Base
import ./LAWS.bend as Laws
import ./Tetris/Game.bend as Game

def Laws.standard_dimensions():
  {==}

def Laws.standard_piece_count():
  {==}

def Laws.empty_not_lost():
  {==}

def Laws.full_contains(piece):
  match piece:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}

def Laws.exhausted_refills(piece):
  match piece:
    case Game.O{}: {==}
    case Game.I{}: {==}
    case Game.S{}: {==}
    case Game.Z{}: {==}
    case Game.T{}: {==}
    case Game.L{}: {==}
    case Game.J{}: {==}

def Laws.shape_cells(piece, rotation):
  match piece rotation:
    case Game.O{} _: {==}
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

def Laws.shape_offsets(piece, rotation):
  match piece rotation:
    case Game.O{} _: {==}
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

def Laws.shape_width(piece, rotation):
  match piece rotation:
    case Game.O{} _: {==}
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

def Laws.window_round_trip(column, board):
  match column board:
    case 0n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 1n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 2n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 3n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 4n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 5n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 6n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 7n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 8n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 9n Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}
    case 10n+p Game.Board{a, b, c, d, e, f, g, h, i, j}: {==}

def Laws.o_rotation(board, remaining, rotation, column):
  {==}

def Laws.right_wall(board, remaining, piece, rotation, extra):
  match piece rotation:
    case Game.O{} _: {==}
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
