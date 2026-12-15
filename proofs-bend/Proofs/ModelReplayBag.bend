import Base
import ../Tetris/Game.bend as G
import ../Tetris/ModelReplay.bend as MR
import ./Arithmetic.bend as A

# The replay's bag as the game's remaining mask (Proofs/ModelReplay.bend).
#
# `MR.Bag` keeps one bit per kind in walk order I J L O S T Z; the game
# keeps the same bag as bits O=1 I=2 S=4 Z=8 T=16 L=32 J=64 of a U32:
#
#   Bag{i, j, l, o, s, t, z}   ->   kmask = o + 2i + 4s + 8z + 16t + 32l + 64j
#
# On a nonempty bag, the game's draw of a kind is available exactly when
# its bit is set, and then leaves the mask of the bag without it
# (`draw_*`); the depth of a walk is the number of set bits (`cnt_*`).
# Each fact is checked on all 128 bags, written out by the ignored
# generator artifacts/w1/replay/gen/gen_bag.py in the worker-1 worktree.

def bitval(b: Bool, v: U32) -> U32:
  Bool.pick(U32, b, v, 0)

# The game's remaining mask of a 7-entry key [i, j, l, o, s, t, z]; 0 for any other list.
def kmask(key: +List<Bool>) -> U32:
  match key:
    case Con{i, Con{j, Con{l, Con{o, Con{s, Con{t, Con{z, Nil{}}}}}}}}:
      U32.or(bitval(o, 1), U32.or(bitval(i, 2), U32.or(bitval(s, 4), U32.or(bitval(z, 8), U32.or(bitval(t, 16), U32.or(bitval(l, 32), bitval(j, 64)))))))
    case _: 0

# The number of set bits of a key.
def cnt(key: +List<Bool>) -> Nat:
  match key:
    case Nil{}: 0n
    case Con{b, +rest}: Bool.pick(Nat, b, 1n+cnt(rest), cnt(rest))

def has(piece: G.Piece, bag: MR.Bag) -> Bool:
  match piece bag:
    case G.I{} MR.Bag{i, j, l, o, s, t, z}: i
    case G.J{} MR.Bag{i, j, l, o, s, t, z}: j
    case G.L{} MR.Bag{i, j, l, o, s, t, z}: l
    case G.O{} MR.Bag{i, j, l, o, s, t, z}: o
    case G.S{} MR.Bag{i, j, l, o, s, t, z}: s
    case G.T{} MR.Bag{i, j, l, o, s, t, z}: t
    case G.Z{} MR.Bag{i, j, l, o, s, t, z}: z

def drawn(+B: G.Board, +bag: MR.Bag, +piece: G.Piece) -> Maybe<&2, G.Turn>:
  Bool.pick(Maybe<&2, G.Turn>, has(piece, bag), Some{G.Turn{B, kmask(MR.key(MR.remove(piece, bag))), piece}}, None{})

# Guarantees: a bag whose key counts 1 + d set bits is not empty.
# Why it matters: a walk at positive depth expands a node whose draws come from its own bag, not a refill.
law nonempty:
  for +bag: MR.Bag
  for +d: Nat
  for dc: {1n+d == cnt(MR.key(bag)) : Nat}
  {MR.is_empty(bag) == False{} : Bool}

def nonempty(bag, d, dc):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({MR.is_empty(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}) == False{} : Bool}, A.false_true(Equal.cong(Nat, Bool, v => Nat.is_eq(v, 0n), 1n+d, 0n, dc)))

# Guarantees: on a nonempty bag the game's remaining mask is below 128.
# Why it matters: every walk node passes the bag part of `P.node_valid`.
law mask_small:
  for +bag: MR.Bag
  {U32.is_zero(U32.shrn(kmask(MR.key(bag)), 7n)) == True{} : Bool}

def mask_small(bag):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: {==}

# Guarantees: on a nonempty bag the game draws I exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on I is the game's draw of I from the same state.
law draw_i:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.I{}) == drawn(B, bag, G.I{}) : Maybe<&2, G.Turn>}

def draw_i(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.I{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.I{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held I lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_i:
  for +bag: MR.Bag
  for here: {has(G.I{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.I{}, bag))) : Nat}

def cnt_i(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.I{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws J exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on J is the game's draw of J from the same state.
law draw_j:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.J{}) == drawn(B, bag, G.J{}) : Maybe<&2, G.Turn>}

def draw_j(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.J{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.J{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held J lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_j:
  for +bag: MR.Bag
  for here: {has(G.J{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.J{}, bag))) : Nat}

def cnt_j(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.J{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws L exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on L is the game's draw of L from the same state.
law draw_l:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.L{}) == drawn(B, bag, G.L{}) : Maybe<&2, G.Turn>}

def draw_l(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.L{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.L{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held L lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_l:
  for +bag: MR.Bag
  for here: {has(G.L{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.L{}, bag))) : Nat}

def cnt_l(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.L{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws O exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on O is the game's draw of O from the same state.
law draw_o:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.O{}) == drawn(B, bag, G.O{}) : Maybe<&2, G.Turn>}

def draw_o(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.O{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.O{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held O lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_o:
  for +bag: MR.Bag
  for here: {has(G.O{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.O{}, bag))) : Nat}

def cnt_o(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.O{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws S exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on S is the game's draw of S from the same state.
law draw_s:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.S{}) == drawn(B, bag, G.S{}) : Maybe<&2, G.Turn>}

def draw_s(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.S{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.S{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held S lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_s:
  for +bag: MR.Bag
  for here: {has(G.S{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.S{}, bag))) : Nat}

def cnt_s(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.S{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws T exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on T is the game's draw of T from the same state.
law draw_t:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.T{}) == drawn(B, bag, G.T{}) : Maybe<&2, G.Turn>}

def draw_t(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.T{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.T{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held T lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_t:
  for +bag: MR.Bag
  for here: {has(G.T{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.T{}, bag))) : Nat}

def cnt_t(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.T{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: on a nonempty bag the game draws Z exactly when the bag holds it, leaving the mask of the bag without it.
# Why it matters: the replay's turn on Z is the game's draw of Z from the same state.
law draw_z:
  for +B: G.Board
  for +bag: MR.Bag
  for ne: {MR.is_empty(bag) == False{} : Bool}
  {G.draw(G.State{B, kmask(MR.key(bag))}, G.Z{}) == drawn(B, bag, G.Z{}) : Maybe<&2, G.Turn>}

def draw_z(B, bag, ne):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: {==}
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: {==}
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: {==}
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: {==}
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: {==}
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: {==}
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: {==}
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: {==}
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: {==}
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: {==}
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: {==}
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: {==}
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: {==}
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: {==}
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: {==}
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: {==}
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: {==}
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: {==}
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: {==}
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: {==}
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: {==}
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: {==}
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: {==}
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: {==}
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: {==}
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: {==}
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: {==}
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: {==}
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: {==}
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: {==}
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: {==}
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: {==}
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: {==}
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: {==}
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: {==}
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: {==}
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: {==}
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: {==}
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: {==}
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: {==}
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: {==}
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: {==}
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: {==}
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: {==}
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: {==}
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: {==}
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: {==}
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: {==}
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: {==}
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: {==}
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: {==}
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: {==}
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: {==}
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: {==}
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: {==}
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: {==}
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: {==}
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: {==}
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: {==}
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: {==}
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: {==}
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: {==}
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: {==}
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({G.draw(G.State{B, kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))}, G.Z{}) == drawn(B, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}, G.Z{}) : Maybe<&2, G.Turn>}, A.false_true(Equal.sym(Bool, True{}, False{}, ne)))

# Guarantees: removing a held Z lowers the bag's count by one.
# Why it matters: the walk's depth stays the number of pieces left in the bag.
law cnt_z:
  for +bag: MR.Bag
  for here: {has(G.Z{}, bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 1n+cnt(MR.key(MR.remove(G.Z{}, bag))) : Nat}

def cnt_z(bag, here):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: {==}
        case True{} True{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} True{} False{} True{}: {==}
        case True{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} True{} True{}: {==}
        case True{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} True{} False{} False{} True{}: {==}
        case True{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} True{} True{}: {==}
        case True{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} True{} False{} True{}: {==}
        case True{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} True{} True{}: {==}
        case True{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} True{} False{} False{} False{} True{}: {==}
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} True{} True{}: {==}
        case True{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} True{} False{} True{}: {==}
        case True{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} True{} True{}: {==}
        case True{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} True{} False{} False{} True{}: {==}
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} True{} True{}: {==}
        case True{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} True{} False{} True{}: {==}
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} True{} True{}: {==}
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} True{} False{} False{} False{} False{} True{}: {==}
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} True{} True{}: {==}
        case True{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} True{} False{} True{}: {==}
        case True{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} True{} True{}: {==}
        case True{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} True{} False{} False{} True{}: {==}
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} True{} True{}: {==}
        case True{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} True{} False{} True{}: {==}
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} True{} True{}: {==}
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} True{} False{} False{} False{} True{}: {==}
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} True{} True{}: {==}
        case True{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} True{} False{} True{}: {==}
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} True{} True{}: {==}
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} True{} False{} False{} True{}: {==}
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} True{} True{}: {==}
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} True{} False{} True{}: {==}
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} True{} True{}: {==}
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case True{} False{} False{} False{} False{} False{} True{}: {==}
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} True{} True{}: {==}
        case False{} True{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} True{} False{} True{}: {==}
        case False{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} True{} True{}: {==}
        case False{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} True{} False{} False{} True{}: {==}
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} True{} True{}: {==}
        case False{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} True{} False{} True{}: {==}
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} True{} True{}: {==}
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} True{} False{} False{} False{} True{}: {==}
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} True{} True{}: {==}
        case False{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} True{} False{} True{}: {==}
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} True{} True{}: {==}
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} True{} False{} False{} True{}: {==}
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} True{} True{}: {==}
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} True{} False{} True{}: {==}
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} True{} True{}: {==}
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} True{} False{} False{} False{} False{} True{}: {==}
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} True{} True{}: {==}
        case False{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} True{} False{} True{}: {==}
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} True{} True{}: {==}
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} True{} False{} False{} True{}: {==}
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} True{} True{}: {==}
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} True{} False{} True{}: {==}
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} True{} True{}: {==}
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} True{} False{} False{} False{} True{}: {==}
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} True{} True{}: {==}
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} True{} False{} True{}: {==}
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} True{} True{}: {==}
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} True{} False{} False{} True{}: {==}
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} True{} True{}: {==}
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} True{} False{} True{}: {==}
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} True{} True{}: {==}
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}}))) : Nat}, A.false_true(here))
        case False{} False{} False{} False{} False{} False{} True{}: {==}
        case False{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 1n+cnt(MR.key(MR.remove(G.Z{}, MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, False{}}))) : Nat}, A.false_true(here))

# Guarantees: an empty bag has no set bits.
# Why it matters: a replay's last piece lands at depth zero with an exhausted bag.
law empty_cnt:
  for +bag: MR.Bag
  for e: {MR.is_empty(bag) == True{} : Bool}
  {cnt(MR.key(bag)) == 0n : Nat}

def empty_cnt(bag, e):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({cnt(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 0n : Nat}, A.false_true(e))
        case False{} False{} False{} False{} False{} False{} False{}: {==}

# Guarantees: an empty bag has the zero mask.
# Why it matters: a replay's last piece lands at depth zero with an exhausted bag.
law empty_mask:
  for +bag: MR.Bag
  for e: {MR.is_empty(bag) == True{} : Bool}
  {kmask(MR.key(bag)) == 0 : U32}

def empty_mask(bag, e):
  match bag:
    case MR.Bag{i, j, l, o, s, t, z}:
      match i j l o s t z:
        case True{} True{} True{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} True{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} True{} False{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} True{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case True{} False{} False{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{True{}, False{}, False{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} True{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, True{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} True{} False{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, True{}, False{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} True{} False{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, True{}, False{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} True{} False{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, True{}, False{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} True{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} True{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} True{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} True{} False{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, True{}, False{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} False{} True{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} False{} True{} False{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, True{}, False{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} False{} False{} True{}: Empty.absurd({kmask(MR.key(MR.Bag{False{}, False{}, False{}, False{}, False{}, False{}, True{}})) == 0 : U32}, A.false_true(e))
        case False{} False{} False{} False{} False{} False{} False{}: {==}

