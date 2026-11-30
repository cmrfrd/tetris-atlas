import Base
import ../Tetris/BoardCodec.bend as Codec
import ./BoardCodec.bend as BaseRank
import ./Arithmetic.bend as A
import ./CodecDifferenceLaws.bend as Laws

def leaf_parts(base: Bool, drop: Bool) ->
  {Codec.size(base) == Nat.add(Codec.size(Bool.and(base, drop)), Codec.size(Bool.and(base, Bool.not(drop)))) : Nat}:
  match base drop:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def regroup(+a: Nat, +b: Nat, +c: Nat, +d: Nat) ->
  {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))),
    A.add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)), A.add_swap(b, c, d)) :
    {Nat.add(a, _) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))),
    A.add_assoc(a, c, Nat.add(b, d)))

def Laws.codec_difference_partition(D, base, exclude, n, context, prefix):
  match n:
    case 0n: leaf_parts(base(context, prefix), exclude(context, prefix))
    case 1n++k:
      +zero = {Con{False{}, prefix} : +List<Bool>}
      +one = {Con{True{}, prefix} : +List<Bool>}
      +lo = Codec.count(k, Codec.build(~D, ~base, k, context, zero))
      +hi = Codec.count(k, Codec.build(~D, ~base, k, context, one))
      +a = Laws.removed(~D, ~base, ~exclude, k, context, zero)
      +b = Laws.kept(~D, ~base, ~exclude, k, context, zero)
      +c = Laws.removed(~D, ~base, ~exclude, k, context, one)
      +d = Laws.kept(~D, ~base, ~exclude, k, context, one)
      %Equal.sym(Nat, lo, Nat.add(a, b), Laws.codec_difference_partition(~D, ~base, ~exclude, k, context, zero)) :
        {Nat.add(_, hi) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
      %Equal.sym(Nat, hi, Nat.add(c, d), Laws.codec_difference_partition(~D, ~base, ~exclude, k, context, one)) :
        {Nat.add(Nat.add(a, b), _) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
      regroup(a, b, c, d)

def Laws.codec_difference_subtract(D, base, exclude, n, context, prefix):
  +old = Codec.count(n, Codec.build(~D, ~base, n, context, prefix))
  +drop = Laws.removed(~D, ~base, ~exclude, n, context, prefix)
  +keep = Laws.kept(~D, ~base, ~exclude, n, context, prefix)
  %Equal.sym(Nat, old, Nat.add(drop, keep), Laws.codec_difference_partition(~D, ~base, ~exclude, n, context, prefix)) :
    {Nat.sub(_, drop) == keep : Nat}
  BaseRank.shifted_sub(drop, keep)

def leaf_subset(+base: Bool, +drop: Bool, inside: {drop == True{} : Bool} -> {base == True{} : Bool}) ->
  {Codec.size(base) == Nat.add(Codec.size(drop), Codec.size(Bool.and(base, Bool.not(drop)))) : Nat}:
  match base drop:
    case False{} False{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: Empty.absurd({0n == 1n : Nat}, A.false_true(inside({==})))

def nonzero_zero(+n: Nat, exact: {1n+n == 0n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat, Bool, a => Nat.is_eq(a, 0n), 1n+n, 0n, exact))

def zero_left(+left: Nat, +right: Nat, empty: {Nat.add(left, right) == 0n : Nat}) -> {left == 0n : Nat}:
  match left:
    case 0n: {==}
    case 1n+k: Empty.absurd({1n+k == 0n : Nat}, nonzero_zero(Nat.add(k, right), empty))

def zero_right(+left: Nat, +right: Nat, empty: {Nat.add(left, right) == 0n : Nat}) -> {right == 0n : Nat}:
  match left:
    case 0n: empty
    case 1n+k: Empty.absurd({right == 0n : Nat}, nonzero_zero(Nat.add(k, right), empty))

def remaining(+left: Nat, +right: Nat, +removed: Nat, exact: {Nat.add(left, right) == removed : Nat}) ->
  {right == Nat.sub(removed, left) : Nat}:
  %exact : {right == Nat.sub(_, left) : Nat}
  Equal.sym(Nat, Nat.sub(Nat.add(left, right), left), right, BaseRank.shifted_sub(left, right))

def next_width(+p: Nat, +n: Nat, +width: Nat, fits: {Nat.add(p, 1n+n) == width : Nat}) ->
  {Nat.add(1n+p, n) == width : Nat}:
  Equal.trans(Nat, 1n+Nat.add(p, n), Nat.add(p, 1n+n), width,
    Equal.sym(Nat, Nat.add(p, 1n+n), 1n+Nat.add(p, n), A.add_succ(p, n)), fits)
