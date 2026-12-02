import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecWideSelectLaws.bend as Select

# 72. Row-sweep evidence for the residual decoder

# Numeric obligations only, covering the current cursor and its descendants.
def Counts_using(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +rules: Residual.Rules, +state: Residual.State) -> Data:
  match n:
    case 0n: Select.Weight(base, fuel, weight(base, 0n, Sweep.Cursor{rules, state}), Residual.mass(0n, rules, state))
    case 1n+k:
      Sigma<&2, &2, Select.Weight(base, fuel, weight(base, 1n+k, Sweep.Cursor{rules, state}), Residual.mass(1n+k, rules, state)),
        _ => Sigma<&2, &2, Counts_using(~weight, base, fuel, k, rules, Residual.step(rules, k, state, False{})),
          _ => Counts_using(~weight, base, fuel, k, rules, Residual.step(rules, k, state, True{}))>>

def Counts(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +rules: Residual.Rules, +state: Residual.State) -> Data:
  Counts_using(~(_ => weight), base, fuel, n, rules, state)

# Guarantees: exact canonical numeric suffix counts suffice for the residual reference decoder.
# Why it matters: the native cursor already uses the residual transition and leaf rule, including states rejected before the leaf.
law codec_residual_counts_using_ready:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +base: Nat
  for +fuel: Nat
  for +n: Nat
  for +rules: Residual.Rules
  for +state: Residual.State
  for counts: Counts_using(~weight, base, fuel, n, rules, state)
  Select.Ready_using(~weight, base, fuel, n, Sweep.Cursor{rules, state}, Residual.reference(n, rules, state))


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


# Guarantees: rejected prefixes have exact canonical zero counts throughout their descendants.
# Why it matters: the decoder can discard every rejected subtree without relying on either row-transfer backend.
law codec_wide_rejected_counts:
  for +base: Nat
  for +fuel: Nat
  for +n: Nat
  for +rules: Residual.Rules
  Counts(~Wide.mass, base, fuel, n, rules, Residual.Rejected{})

# Guarantees: every native prefix count is exact and canonical when at most four bits remain and one digit can store sixteen.
# Why it matters: this provides checked numerical counts for the whole short suffix, including both terminal outcomes.
law codec_wide_short_counts:
  for +base: Nat
  for +fuel: Nat
  for +n: Nat
  for +rules: Residual.Rules
  for +state: Residual.State
  for +short: {Nat.is_le(n, 4n) == True{} : Bool}
  for +roomy: {Nat.is_lt(16n, base) == True{} : Bool}
  Counts(~Wide.mass, base, 1n+fuel, n, rules, state)
