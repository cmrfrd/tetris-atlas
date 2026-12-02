import Base
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitsLaws.bend as Values
import ./CodecWideSelectLaws.bend as Wide

# 413. Public bounds checks for native codec IDs

# Guarantees: the actual codec guard rejects malformed digits and otherwise accepts exactly the IDs below the represented count.
# Why it matters: structural and filtered plans can use the same proof at the public decoder boundary.
law codec_public_id_guard_exact:
  for +quota: Nat
  for +id: Digits.Number
  for +capacity: Digits.Number
  for +count: Nat
  for size: Wide.Weight(1n+quota,11n,capacity,count)
  {Digits.contains_at(1n+quota,id,capacity) ==
    Bool.and(Digits.valid_through_at(1n+quota,11n,id),Nat.is_lt(Values.value(1n+quota,id),count)) : Bool}
