import Base
import ../Tetris/BoardCodec.bend as Codec
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Values
import ./CodecRoofWordRouteLaws.bend as Route
import ./CodecWideSelectLaws.bend as Wide
import ./CodecWordPopulationLaws.bend as Words

# 406. Full catalog digit capacity

def table(+n: Nat, key: Catalog.Key, prefix: +List<Bool>) -> Codec.Table<n>:
  Codec.build(~Catalog.Key, ~Catalog.structural, n, key, Words.seen(Route.grow(prefix, Words.Root{})))

# Guarantees: the native eleven-digit capacity is strictly larger than the number of binary words across a 14-by-28 board.
# Why it matters: even the largest supported catalog fits without a smaller suffix cutoff.
law codec_catalog_native_digit_ceiling:
  {Nat.is_le(1n+Nat.pow(2n,392n),Nat.pow(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n)) == True{} : Bool}

# Guarantees: a normalized number that represents a fitting catalog prefix count fits within eleven native digits.
# Why it matters: exactness and normalization suffice for the digit budget at every supported key.
law codec_catalog_prefix_digits_fit:
  for +n: Nat
  for +key: Catalog.Key
  for +prefix: +List<Bool>
  for +room: Nat
  for +number: Digits.Number
  for valid: {Catalog.valid(key) == True{} : Bool}
  for fits: {Nat.add(List.length(&2, Bool, prefix), n) == Catalog.width(key) : Nat}
  for normal: Sub.Valid(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),room,number)
  for +exact: {Values.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) ==
    Codec.count(n,table(n,key,prefix)) : Nat}
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,Codec.count(n,table(n,key,prefix)))
