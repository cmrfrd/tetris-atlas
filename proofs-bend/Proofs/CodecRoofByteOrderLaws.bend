import Base
import ./CodecRoofColumnRankLaws.bend as Rank

# 444. Natural and lexical order on upper bits

def value(+width: Nat,word: Word(width)) -> Nat:
  match width word:
    case 0n WNil{}: 0n
    case 1n++k WCon{False{},tail}: value(k,tail)
    case 1n++k WCon{True{},tail}: Nat.add(Nat.pow(2n,k),value(k,tail))

# Guarantees: the big-endian natural value fits its declared word width.
# Why it matters: a leading bit distinguishes two words regardless of their suffixes.
law codec_roof_byte_order_width:
  for +width: Nat
  for +word: Word(width)
  {Nat.is_le(1n+value(width,word),Nat.pow(2n,width)) == True{} : Bool}

# Guarantees: lexical prefix comparison equals natural comparison of big-endian bit values.
# Why it matters: a strict numeric upper-byte interval represents exactly the ordered blocks skipped by rank.
law codec_roof_byte_order_exact:
  for +width: Nat
  for +left: Word(width)
  for +right: Word(width)
  {Rank.compare(width,left,right) == Nat.cmp(value(width,left),value(width,right)) : Cmp}
