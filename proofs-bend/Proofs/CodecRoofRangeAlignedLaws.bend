import Base
import ./CodecRoofColumnRankLaws.bend as Rank
import ./CodecRoofGridLaws.bend as Grid
import ./CodecRoofRangeWordOrderLaws.bend as Order
import ./CodecRoofWordIntervalLaws.bend as Interval
import ./CodecWordPopulationLaws.bend as Words

# 453. Strict roof cutoffs at column-aligned routes

def after(+size: Nat,offset: Nat,+bound: Word(8n),word: Word(size)) -> Bool:
  match size offset word:
    case 0n _ WNil{}: True{}
    case 1n+k 0n bits:
      Cmp.is_lt(Rank.compare(8n,Grid.fit(8n,1n+k,bits),bound))
    case 1n+k 1n+j WCon{_,tail}: after(k,j,bound,tail)

def earlier(+left: Nat,+bound: Word(8n),word: Word(8n+left)) -> Bool:
  after(8n+left,0n,bound,word)

def bits(route: Words.Route,offset: Nat) -> Nat:
  match route:
    case Words.Root{}: offset
    case Words.Branch{_,parent}: bits(parent,1n+offset)

# Guarantees: the offset accumulated by the rank route is the length of its chronological prefix.
# Why it matters: callers can check column alignment on the actual bits passed to the range counter.
law codec_roof_range_route_length:
  for +route: Words.Route
  {bits(route,0n) == List.length(&2,Bool,Interval.forward(route,[])) : Nat}

# Guarantees: skipping whole columns in the encoded board gives the same upper comparison as selecting the requested column.
# Why it matters: alignment links the byte position passed to the native counter to the chronological rank walk.
law codec_roof_range_encoded_at:
  for +column: Nat
  for +width: Nat
  for +bound: Word(8n)
  for +word: Word(Nat.mul(width,20n))
  {Order.admits(column,width,bound,word) ==
    after(Nat.mul(width,20n),Nat.mul(column,20n),bound,word) : Bool}

# Guarantees: at a route whose length is exactly the selected column offset, the full-word cutoff gives the same decision as the first eight unread bits.
# Why it matters: the same exclusion count can be used by the physical slicer and by rank after traversing the fixed prefix.
law codec_roof_range_route_aligned:
  for +route: Words.Route
  for +left: Nat
  for +offset: Nat
  for +bound: Word(8n)
  for +suffix: Word(8n+left)
  for aligned: {offset == bits(route,0n) : Nat}
  {after(Words.full_size(route,8n+left),offset,bound,Words.fill(route,8n+left,suffix)) ==
    earlier(left,bound,suffix) : Bool}
