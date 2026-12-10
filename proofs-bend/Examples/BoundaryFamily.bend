import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoundaryFamily.bend as F

# Small literal runs of the computed boundary-family strategy.

def anything(board: G.Board) -> Bool:
  True{}

# The board left by an O at the left wall.
def o_left() -> G.Board:
  G.Board{3, 3, 0, 0, 0, 0, 0, 0, 0, 0}

def family() -> +List<G.Board>:
  [o_left()]

# Only O remains: one placement exhausts the bag.
def last_o() -> G.State:
  G.State{G.empty(), 1}

# O and I remain: two placements exhaust the bag.
def last_oi() -> G.State:
  G.State{G.empty(), 3}

def one_level_wins() -> {F.wins(~F.every_move, ~anything, 1n, last_o()) == True{} : Bool}:
  {==}

def two_levels_win() -> {F.wins(~F.every_move, ~anything, 2n, last_oi()) == True{} : Bool}:
  {==}

# The first O candidate lands exactly on the listed board.
def listed_landing_wins() -> {F.wins(~F.every_move, ~(board => F.listed(family(), board)), 1n, last_o()) == True{} : Bool}:
  {==}

# A refilled bag is not exhausted after one placement.
def early_stop_fails() -> {F.wins(~F.every_move, ~anything, 1n, G.State{G.empty(), 0}) == False{} : Bool}:
  {==}

# An empty family accepts no final board.
def empty_family_fails() -> {F.wins(~F.every_move, ~(board => F.listed([], board)), 1n, last_o()) == False{} : Bool}:
  {==}

# No candidate moves means no reply to an available piece.
def no_moves_fail() -> {F.wins(~(turn => []), ~anything, 1n, last_o()) == False{} : Bool}:
  {==}

# An empty family list is closed vacuously.
def empty_closed() -> {F.closed(~F.every_move, ~anything, []) == True{} : Bool}:
  {==}
