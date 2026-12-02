import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecDigitsLaws.bend as Values
import ./CodecDigitSubtract.bend as Sub

# 69. Structural native selection walk

def Weight(+base: Nat, +fuel: Nat, +actual: Digits.Number, +count: Nat) -> Data:
  Sigma<&2, &2, {Values.value(base, actual) == count : Nat}, _ => Sub.Valid(base, fuel, actual)>

# The row sweep and the reference table must agree at this prefix, including
# the terminal test at each leaf. Only prefixes in this subtree are required.
def Ready_using(~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +cursor: Sweep.Cursor, +table: Codec.Table<n>) -> Data:
  match n table:
    case 0n Codec.Table{total, accept}:
      Sigma<&2, &2, Weight(base, fuel, weight(base, 0n, cursor), total), _ => {Sweep.accepts(cursor) == accept : Bool}>
    case 1n++k Codec.Table{total, Codec.Fork{zero, one}}:
      Sigma<&2, &2, Weight(base, fuel, weight(base, 1n+k, cursor), total),
        _ => Sigma<&2, &2, Ready_using(~weight, base, fuel, k, Sweep.step(k, cursor, False{}), zero),
          _ => Ready_using(~weight, base, fuel, k, Sweep.step(k, cursor, True{}), one)>>

def Ready(~weight: Nat -> Sweep.Cursor -> Digits.Number, +base: Nat, +fuel: Nat,
  +n: Nat, +cursor: Sweep.Cursor, +table: Codec.Table<n>) -> Data:
  Ready_using(~(_ => weight), base, fuel, n, cursor, table)

# Guarantees: when each prefix supplies its exact canonical count and leaves agree, the structural native walk decodes as the reference for every canonical index.
# Why it matters: both successful words and rejected out-of-range indices follow the same interval splits down to the same leaf test.
law codec_wide_select_using_exact:
  for ~weight: Nat -> Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for +ready: Ready_using(~weight, 1n+quota, fuel, n, cursor, table)
  for id_ok: Sub.Valid(1n+quota, fuel, id)
  {Wide.select_using(~weight, 1n+quota, n, cursor, id) == Codec.select(n, table, Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}

# Guarantees: the radix-independent counter interface gives the same checked selection result when weights and leaves agree.
# Why it matters: both successful words and rejected out-of-range indices follow the same interval splits down to the same leaf test.
law codec_wide_select_exact:
  for ~weight: Nat -> Sweep.Cursor -> Digits.Number
  for +quota: Nat
  for +fuel: Nat
  for +n: Nat
  for +cursor: Sweep.Cursor
  for +table: Codec.Table<n>
  for +id: Digits.Number
  for +ready: Ready(~weight, 1n+quota, fuel, n, cursor, table)
  for id_ok: Sub.Valid(1n+quota, fuel, id)
  {Wide.select_at(~weight, 1n+quota, n, cursor, id) == Codec.select(n, table, Values.value(1n+quota, id)) : Maybe<&2, Word(n)>}
