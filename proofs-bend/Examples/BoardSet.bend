import Base
import ../Tetris/Game.bend as G
import ../Tetris/BoardSet.bend as S

# Small literal checks of the board set, evaluated by the proof checker.

def a() -> G.Board:
  G.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 0}

def b() -> G.Board:
  G.Board{0, 0, 0, 0, 0, 0, 1, 1, 1, 1}

def c() -> G.Board:
  G.Board{3, 1, 0, 0, 0, 0, 0, 0, 0, 7}

def d() -> G.Board:
  G.Board{1, 1, 1, 1, 0, 0, 0, 0, 0, 1}

def small() -> S.BoardSet:
  S.insert(S.insert(S.insert(S.empty(), a()), b()), c())

def empty_misses() -> {S.has(S.empty(), a()) == False{} : Bool}:
  {==}

def has_a() -> {S.has(small(), a()) == True{} : Bool}:
  {==}

def has_b() -> {S.has(small(), b()) == True{} : Bool}:
  {==}

def has_c() -> {S.has(small(), c()) == True{} : Bool}:
  {==}

def misses_d() -> {S.has(small(), d()) == False{} : Bool}:
  {==}

def misses_empty_board() -> {S.has(small(), G.empty()) == False{} : Bool}:
  {==}

def duplicate_kept_once() -> {S.size(S.insert(small(), b())) == 3n : Nat}:
  {==}

def size_three() -> {S.size(small()) == 3n : Nat}:
  {==}

def from_list_has() -> {S.has(S.from_list([a(), b(), c(), a()]), c()) == True{} : Bool}:
  {==}

def from_list_misses() -> {S.has(S.from_list([a(), b(), c()]), d()) == False{} : Bool}:
  {==}
