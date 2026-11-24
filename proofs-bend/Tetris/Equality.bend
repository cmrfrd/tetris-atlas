import Base
import ./Game.bend as G

# Exact list membership: a head equality or a witness in the tail.
# Shared by policy states, inverse candidates, actions and submasks.
def Member(-A: Data, +value: A, values: +List<A>) -> Data:
  match values:
    case Nil{}: Empty
    case Con{head, tail}: Either<&2, &2, {value == head : A}, Member(A, value, tail)>

def column_same(left: U32, right: U32) -> Bool:
  U32.is_eq(left, right)

def board_same(left: G.Board, right: G.Board) -> Bool:
  G.Board{a, b, c, d, e, f, g, h, i, j} = left
  G.Board{p, q, r, s, t, u, v, w, x, y} = right
  Bool.and(column_same(a, p), Bool.and(column_same(b, q), Bool.and(column_same(c, r), Bool.and(column_same(d, s), Bool.and(column_same(e, t), Bool.and(column_same(f, u), Bool.and(column_same(g, v), Bool.and(column_same(h, w), Bool.and(column_same(i, x), Bool.and(column_same(j, y), True{}))))))))))

def state_same(left: G.State, right: G.State) -> Bool:
  G.State{a, am} = left
  G.State{b, bm} = right
  Bool.and(board_same(a, b), column_same(am, bm))
