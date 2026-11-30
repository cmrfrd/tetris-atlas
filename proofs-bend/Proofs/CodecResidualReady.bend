import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecMass.bend as Mass
import ./CodecResidualReadyLaws.bend as Laws
import ./CodecWideSelect.bend as SelectProofs
import ./CodecWideSelectLaws.bend as Select

def move_weight(+base: Nat, +fuel: Nat, +weight: Digits.Number, +count: Nat, +next: Nat,
  equality: {count == next : Nat}, valid: Select.Weight(base, fuel, weight, count)) ->
  Select.Weight(base, fuel, weight, next):
  %equality : Select.Weight(base, fuel, weight, _)
  valid

def fork_ready(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat, +n: Nat,
  +rules: Residual.Rules, +state: Residual.State,
  own: Select.Weight(base, fuel, weight(1n+n, Sweep.Cursor{rules, state}), Residual.mass(1n+n, rules, state)),
  zero: Select.Ready(~weight, base, fuel, n, Sweep.step(n, Sweep.Cursor{rules, state}, False{}), Residual.reference(n, rules, Residual.step(rules, n, state, False{}))),
  one: Select.Ready(~weight, base, fuel, n, Sweep.step(n, Sweep.Cursor{rules, state}, True{}), Residual.reference(n, rules, Residual.step(rules, n, state, True{})))) ->
  Select.Ready(~weight, base, fuel, 1n+n, Sweep.Cursor{rules, state}, Residual.reference(1n+n, rules, state)):
  +actual = weight(1n+n, Sweep.Cursor{rules, state})
  +reference = Residual.reference(1n+n, rules, state)
  +z = Residual.reference(n, rules, Residual.step(rules, n, state, False{}))
  +o = Residual.reference(n, rules, Residual.step(rules, n, state, True{}))
  +fork = Codec.fork(n, z, o)
  +same = Mass.reference_fork(n, rules, state)
  +count = Residual.mass(1n+n, rules, state)
  %Equal.sym(Codec.Table<1n+n>, reference, fork, same) : Select.Ready(~weight, base, fuel, 1n+n, Sweep.Cursor{rules, state}, _)
  (move_weight(base, fuel, actual, count, Codec.count(1n+n, fork),
    Equal.trans(Nat, count, Codec.count(1n+n, reference), Codec.count(1n+n, fork),
      Mass.scalar_exact(1n+n, rules, state), Equal.cong(Codec.Table<1n+n>, Nat, table => Codec.count(1n+n, table), reference, fork, same)), own),
    zero, one)

def Laws.codec_residual_counts_ready_for_select(weight, base, fuel, n, rules, state, counts):
  match n:
    case 0n:
      +actual = weight(0n, Sweep.Cursor{rules, state})
      (move_weight(base, fuel, actual, Residual.mass(0n, rules, state), Codec.size(Residual.accepts(state)),
        Mass.scalar_exact(0n, rules, state), counts), {==})
    case 1n++k:
      (own, zero, one) = counts
      fork_ready(~weight, base, fuel, k, rules, state, own,
        Laws.codec_residual_counts_ready_for_select(~weight, base, fuel, k, rules, Residual.step(rules, k, state, False{}), zero),
        Laws.codec_residual_counts_ready_for_select(~weight, base, fuel, k, rules, Residual.step(rules, k, state, True{}), one))
