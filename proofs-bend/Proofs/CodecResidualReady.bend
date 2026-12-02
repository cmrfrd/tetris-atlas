import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./Arithmetic.bend as A
import ./CodecDigitSubtract.bend as Sub
import ./CodecWide.bend as Bounds
import ./Policy.bend as Policy
import ./CodecMass.bend as Mass
import ./CodecResidualReadyLaws.bend as Laws
import ./CodecWideSelect.bend as SelectProofs
import ./CodecWideSelectLaws.bend as Select

def move_weight(+base: Nat, +fuel: Nat, +weight: Digits.Number, +count: Nat, +next: Nat,
  equality: {count == next : Nat}, valid: Select.Weight(base, fuel, weight, count)) ->
  Select.Weight(base, fuel, weight, next):
  %equality : Select.Weight(base, fuel, weight, _)
  valid

def fork_ready(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat, +n: Nat,
  +rules: Residual.Rules, +state: Residual.State,
  own: Select.Weight(base, fuel, weight(base, 1n+n, Sweep.Cursor{rules, state}), Residual.mass(1n+n, rules, state)),
  zero: Select.Ready_using(~weight, base, fuel, n, Sweep.step(n, Sweep.Cursor{rules, state}, False{}), Residual.reference(n, rules, Residual.step(rules, n, state, False{}))),
  one: Select.Ready_using(~weight, base, fuel, n, Sweep.step(n, Sweep.Cursor{rules, state}, True{}), Residual.reference(n, rules, Residual.step(rules, n, state, True{})))) ->
  Select.Ready_using(~weight, base, fuel, 1n+n, Sweep.Cursor{rules, state}, Residual.reference(1n+n, rules, state)):
  +actual = weight(base, 1n+n, Sweep.Cursor{rules, state})
  +reference = Residual.reference(1n+n, rules, state)
  +z = Residual.reference(n, rules, Residual.step(rules, n, state, False{}))
  +o = Residual.reference(n, rules, Residual.step(rules, n, state, True{}))
  +fork = Codec.fork(n, z, o)
  +same = Mass.reference_fork(n, rules, state)
  +count = Residual.mass(1n+n, rules, state)
  %Equal.sym(Codec.Table<1n+n>, reference, fork, same) : Select.Ready_using(~weight, base, fuel, 1n+n, Sweep.Cursor{rules, state}, _)
  (move_weight(base, fuel, actual, count, Codec.count(1n+n, fork),
    Equal.trans(Nat, count, Codec.count(1n+n, reference), Codec.count(1n+n, fork),
      Mass.scalar_exact(1n+n, rules, state), Equal.cong(Codec.Table<1n+n>, Nat, table => Codec.count(1n+n, table), reference, fork, same)), own),
    zero, one)

def Laws.codec_residual_counts_using_ready(weight, base, fuel, n, rules, state, counts):
  match n:
    case 0n:
      +actual = weight(base, 0n, Sweep.Cursor{rules, state})
      (move_weight(base, fuel, actual, Residual.mass(0n, rules, state), Codec.size(Residual.accepts(state)),
        Mass.scalar_exact(0n, rules, state), counts), {==})
    case 1n++k:
      (own, zero, one) = counts
      fork_ready(~weight, base, fuel, k, rules, state, own,
        Laws.codec_residual_counts_using_ready(~weight, base, fuel, k, rules, Residual.step(rules, k, state, False{}), zero),
        Laws.codec_residual_counts_using_ready(~weight, base, fuel, k, rules, Residual.step(rules, k, state, True{}), one))


def Laws.codec_residual_counts_ready_for_select(weight, base, fuel, n, rules, state, counts):
  Laws.codec_residual_counts_using_ready(~(_ => weight), base, fuel, n, rules, state, counts)

def Laws.codec_wide_rejected_counts(base, fuel, n, rules):
  match n rules:
    case 0n Residual.Rules{_, _}: ({==}, Sub.zero_valid(base, fuel))
    case 1n++k Residual.Rules{_, _}:
      +children = Laws.codec_wide_rejected_counts(base, fuel, k, rules)
      (({==}, Sub.zero_valid(base, fuel)), children, children)

def terminal_bound(accepted: Bool) -> {Nat.is_le(Codec.size(accepted), 1n) == True{} : Bool}:
  match accepted:
    case False{}: {==}
    case True{}: {==}

def double_bound(+left: Nat, +right: Nat, +cap: Nat,
  left_ok: {Nat.is_le(left, cap) == True{} : Bool}, right_ok: {Nat.is_le(right, cap) == True{} : Bool}) ->
  {Nat.is_le(Nat.add(left, right), Nat.mul(2n, cap)) == True{} : Bool}:
  +sum = Nat.add(left, right)
  +middle = Nat.add(cap, right)
  +twice = Nat.add(cap, cap)
  +product = Nat.mul(2n, cap)
  A.le_right(sum, twice, product,
    Equal.cong(Nat, Nat, x => Nat.add(cap, x), cap, Nat.add(cap, 0n), Equal.sym(Nat, Nat.add(cap, 0n), cap, A.add_zero(cap))),
    A.le_trans(sum, middle, twice, A.add_right(left, cap, right, left_ok), A.add_left(cap, right, cap, right_ok)))

def mass_bound(+n: Nat, +rules: Residual.Rules, +state: Residual.State) ->
  {Nat.is_le(Residual.mass(n, rules, state), Nat.pow(2n, n)) == True{} : Bool}:
  match n state:
    case 0n Residual.Rejected{}: {==}
    case 0n Residual.Live{_, _, _, _, _}: terminal_bound(Residual.accepts(state))
    case 1n+k Residual.Rejected{}: A.zero_le(Nat.pow(2n, 1n+k))
    case 1n++k Residual.Live{_, _, _, _, _}:
      +zero = Residual.step(rules, k, state, False{})
      +one = Residual.step(rules, k, state, True{})
      double_bound(Residual.mass(k, rules, zero), Residual.mass(k, rules, one), Nat.pow(2n, k),
        mass_bound(k, rules, zero), mass_bound(k, rules, one))

def le_then_lt(+x: Nat, +y: Nat, +z: Nat, le: {Nat.is_le(x, y) == True{} : Bool}, lt: {Nat.is_lt(y, z) == True{} : Bool}) ->
  {Nat.is_lt(x, z) == True{} : Bool}:
  match x y z:
    case 0n 0n 0n: lt
    case 0n _ 1n+k: {==}
    case _ 1n+y 0n: lt
    case 1n+x 0n _: Empty.absurd({Nat.is_lt(1n+x, z) == True{} : Bool}, A.false_true(le))
    case 1n++x 1n++y 1n++z: le_then_lt(x, y, z, le, lt)

def scalar_weight(+base: Nat, +fuel: Nat, +count: Nat, roomy: {Nat.is_lt(count, base) == True{} : Bool}) ->
  Select.Weight(base, 1n+fuel, Digits.single(count), count):
  match count:
    case 0n: ({==}, {==})
    case 1n+k:
      ({==}, Policy.and_intro(Nat.is_lt(1n+k, base), Digits.valid_through_at(base, fuel, Digits.NumberZero{}),
        roomy, Sub.zero_valid(base, fuel)))

def move_number(+base: Nat, +fuel: Nat, +before: Digits.Number, +after: Digits.Number, +count: Nat,
  same: {before == after : Digits.Number}, weight: Select.Weight(base, fuel, before, count)) ->
  Select.Weight(base, fuel, after, count):
  %same : Select.Weight(base, fuel, _, count)
  weight

def short_lift(+n: Nat, +rules: Residual.Rules, +state: Residual.State, short: {Nat.is_le(n, 4n) == True{} : Bool}) ->
  {Digits.single(Residual.mass(n, rules, state)) == Wide.mass(n, Sweep.Cursor{rules, state}) : Digits.Number}:
  match n state:
    case 0n Residual.Rejected{}: {==}
    case 1n+k Residual.Rejected{}: {==}
    case 0n Residual.Live{_, _, _, _, _}: {==}
    case 1n Residual.Live{_, _, _, _, _}: {==}
    case 2n Residual.Live{_, _, _, _, _}: {==}
    case 3n Residual.Live{_, _, _, _, _}: {==}
    case 4n Residual.Live{_, _, _, _, _}: {==}
    case 5n+k Residual.Live{_, _, _, _, _}:
      Empty.absurd({Digits.single(Residual.mass(5n+k,rules,state)) == Wide.mass(5n+k,Sweep.Cursor{rules,state}) : Digits.Number},
        A.false_true(short))

def short_weight(+base: Nat, +fuel: Nat, +n: Nat, +rules: Residual.Rules, +state: Residual.State,
  +short: {Nat.is_le(n, 4n) == True{} : Bool}, roomy: {Nat.is_lt(16n, base) == True{} : Bool}) ->
  Select.Weight(base, 1n+fuel, Wide.mass(n, Sweep.Cursor{rules, state}), Residual.mass(n, rules, state)):
  +size = Residual.mass(n, rules, state)
  move_number(base, 1n+fuel, Digits.single(size), Wide.mass(n, Sweep.Cursor{rules, state}), size, short_lift(n, rules, state, short),
    scalar_weight(base, fuel, size, le_then_lt(size, 16n, base,
      A.le_trans(size, Nat.pow(2n, n), 16n, mass_bound(n, rules, state), Bounds.pow_exponent(n, 4n, 2n, short, {==})), roomy)))

def short_leaf(+base: Nat,+fuel: Nat,+rules: Residual.Rules,+state: Residual.State,
  ready: Select.Weight(base,1n+fuel,Wide.mass(0n,Sweep.Cursor{rules,state}),Residual.mass(0n,rules,state))) ->
  Laws.Counts(~Wide.mass,base,1n+fuel,0n,rules,state):
  (value,valid) = ready
  (value,valid)

def Laws.codec_wide_short_counts(base, fuel, n, rules, state, short, roomy):
  match n:
    case 0n:
      short_leaf(base,fuel,rules,state,short_weight(base,fuel,0n,rules,state,short,roomy))
    case 1n++k:
      +child_ok = A.le_trans(k, 1n+k, 4n, A.le_step(k, k, A.le_refl(k)), short)
      (short_weight(base, fuel, 1n+k, rules, state, short, roomy),
        Laws.codec_wide_short_counts(base, fuel, k, rules, Residual.step(rules, k, state, False{}), child_ok, roomy),
        Laws.codec_wide_short_counts(base, fuel, k, rules, Residual.step(rules, k, state, True{}), child_ok, roomy))
