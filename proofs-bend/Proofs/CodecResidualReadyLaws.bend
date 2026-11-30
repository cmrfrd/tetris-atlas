import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecWideSelectLaws.bend as Select

# 72. Row-sweep evidence for the residual decoder

# Numeric obligations only, covering the current cursor and its descendants.
def Counts(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +rules: Residual.Rules, +state: Residual.State) -> Data:
  match n:
    case 0n: Select.Weight(base, fuel, weight(0n, Sweep.Cursor{rules, state}), Residual.mass(0n, rules, state))
    case 1n+k:
      Sigma<&2, &2, Select.Weight(base, fuel, weight(1n+k, Sweep.Cursor{rules, state}), Residual.mass(1n+k, rules, state)),
        _ => Sigma<&2, &2, Counts(~weight, base, fuel, k, rules, Residual.step(rules, k, state, False{})),
          _ => Counts(~weight, base, fuel, k, rules, Residual.step(rules, k, state, True{}))>>

# Guarantees: exact canonical numeric suffix counts suffice for the residual reference decoder.
# Why it matters: the native cursor already uses the residual transition and leaf rule, including states rejected before the leaf.
law codec_residual_counts_ready_for_select:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +fuel: Nat
  for +n: Nat
  for +rules: Residual.Rules
  for +state: Residual.State
  for counts: Counts(~weight, base, fuel, n, rules, state)
  Select.Ready(~weight, base, fuel, n, Sweep.Cursor{rules, state}, Residual.reference(n, rules, state))
