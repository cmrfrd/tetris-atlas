import Base
import ./CodecRoofBandsLaws.bend as Bands
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofWordLaws.bend as Physical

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


# Guarantees: reversing a native bottom-first word gives the same value in the codec's top-first order.
# Why it matters: the packed upper bits and the chronological prefix can use one numeric range bound.
law codec_roof_byte_order_physical_value:
  for +width: Nat
  for +word: Word(width)
  {value(width,Physical.flip(width,word)) == Word.to_nat(width,word) : Nat}


def upper_word(+column: Word(20n)) -> Word(8n):
  Physical.flip(8n,Bands.drop(12n,8n,column))

def upper_code(+column: Word(20n)) -> Nat:
  U32.to_nat(U32.shrn(U32{Grid.fit(32n,20n,column)},12n))

# Guarantees: shifting a packed playable column by twelve gives the top-eight codec prefix's value.
# Why it matters: the production byte filter can compare the exact physical upper block in its native representation.
law codec_roof_byte_order_upper_projection:
  for +column: Word(20n)
  {upper_code(column) == value(8n,upper_word(column)) : Nat}

# Guarantees: a strict numeric byte cutoff is the same test as chronological order against that upper prefix.
# Why it matters: the upper-range count can replace the skipped lexicographic prefix blocks.
law codec_roof_byte_order_upper_cut:
  for +column: Word(20n)
  for +bound: Word(8n)
  {Nat.is_lt(upper_code(column),value(8n,bound)) == Cmp.is_lt(Rank.compare(8n,upper_word(column),bound)) : Bool}

# Guarantees: the physical upper block is exactly the first eight bits that the full column contributes to the codec.
# Why it matters: the native cutoff names the same prefix subtrees as the board rank walk.
law codec_roof_byte_order_upper_prefix:
  for +column: Word(20n)
  {Grid.fit(8n,20n,Physical.flip(20n,column)) == upper_word(column) : Word(8n)}
