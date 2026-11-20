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
