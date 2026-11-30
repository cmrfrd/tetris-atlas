# Geometry-only representative. The raw byte still supplies row observations
# and the charge by holes and occupied cells in the weighted counter.
import Base
import ./CodecRoof.bend as Roof
import ./CodecRoofProfile.bend as Profile
import ./Game.bend as Game

def order_code(order: Cmp) -> U32:
  match order:
    case LT{}: 1
    case EQ{}: 2
    case GT{}: 3

def distance(+column: U32, +raw: U32, +shift: Nat) -> Nat:
  +sprite = U32.shrn(Game.packed_cells(raw), shift)
  Game.distance(raw, U32.and(column, U32.not(sprite)))

def accepted(fits: Bool, column: U32, raw: U32, +shift: Nat) -> U32:
  match fits:
    case False{}: 0
    case True{}: order_code(Nat.cmp(distance(column, raw, shift), shift))

def observe(+column: U32, +raw: U32, +shift: Nat) -> U32:
  accepted(Roof.lane_ok(column, U32.shrn(Game.packed_cells(raw), shift)), column, raw, shift)

def shifts(+count: Nat, +left: U32, +right: U32, +raw: U32) -> Bool:
  match count:
    case 0n: True{}
    case 1n+k:
      Bool.and(U32.is_eq(observe(left, raw, k), observe(right, raw, k)), shifts(k, left, right, raw))

def lanes() -> +List<U32>:
  [0, Game.col_1000(), Game.col_1100(), Game.col_0100(), Game.col_1111(), Game.col_0110(), Game.col_1110(), Game.col_0010()]

def compare_lanes(+count: Nat, raws: +List<U32>, +left: U32, +right: U32) -> Bool:
  match raws:
    case Nil{}: True{}
    case Con{raw, rest}: Bool.and(shifts(count, left, right, raw), compare_lanes(count, rest, left, right))

def agrees_at(count: Nat, +left: U32, +right: U32) -> Bool:
  Bool.and(Nat.is_eq(Game.height(left), Game.height(right)), compare_lanes(count, lanes(), left, right))

def agrees(left: U32, right: U32) -> Bool:
  agrees_at(33n, left, right)

def select(checked: Bool, left: U32, right: U32) -> U32:
  match checked:
    case True{}: right
    case False{}: left

def choose(count: Nat, +raw: U32, +candidate: U32) -> U32:
  select(agrees_at(count, raw, candidate), raw, candidate)

def representative_at(count: Nat, +raw: U32) -> U32:
  choose(count, raw, Profile.filled(Profile.read(raw)))

def representative(raw: U32) -> U32:
  representative_at(33n, raw)
