import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecRowWordListLaws.bend as Words
import ./CodecWeightedPascalLaws.bend as Pascal

# 379. Physical row coefficients of the unrestricted sweep

type Query is Data:
  Query{width: Nat, modulus: Nat, need: Nat, row: Free.Row}

def lane(residue: Nat) -> Nat:
  match residue:
    case 0n: 0n
    case 1n: 1n
    case 2n: 2n
    case 3n+k: 3n

def same_lane(need: Nat,residue: Nat) -> Bool:
  Nat.is_eq(lane(need),lane(residue))

def allowed_row(+width: Nat,+modulus: Nat,+need: Nat,allowed: Bool,full: Bool,occupied: Bool,+filled: Nat) -> Bool:
  Bool.and(Bool.and(allowed,Free.allows_row(width,filled,full,occupied,True{})),
    same_lane(need,Nat.mod(filled,modulus)))

def allowed_score(width: Nat,modulus: Nat,need: Nat,allowed: Bool,full: Bool,occupied: Bool,filled: Nat) -> Nat:
  Free.flag(allowed_row(width,modulus,need,allowed,full,occupied,filled))

def choices(query: Query,+filled: Nat) -> Nat:
  Query{+width,+modulus,+need,Free.Row{zero,one,+full,+occupied,_}} = query
  Nat.add(allowed_score(width,modulus,need,zero,full,occupied,filled),
    allowed_score(width,modulus,need,one,full,occupied,1n+filled))

# Guarantees: the actual coefficient loop counts one contribution per legal physical row in the requested lane.
# Why it matters: a convolved coefficient is a labelled row count with the same fixed-cell and full-row decisions as the tracked sweep.
law codec_free_row_physical_coefficients:
  for +suffix: Nat
  for +modulus: Nat
  for +need: Nat
  for +row: Free.Row
  -query : Query = Query{1n+suffix,modulus,need,row}
  {Free.bin(~Nat,need,Free.coefficients(suffix,0n,1n,1n+suffix,modulus,row,Free.zero_bins(~Nat,0n))) ==
    Sum.sum(~Words.Bits(),~Pascal.Position<Query>,~Pascal.score(~Query,~(q => filled => choices(q,filled))),Words.words(suffix),Pascal.Position{suffix,0n,query}) : Nat}

# Guarantees: for a valid modulus and destination, the physical lane test is exact remainder equality.
# Why it matters: the fourth bin never aliases a different residue for a catalog query.
law codec_free_row_physical_residue_lane:
  for +quota: Nat
  for +need: Nat
  for +occupied: Nat
  for +fits: {Nat.is_le(quota,3n) == True{} : Bool}
  for target: {Nat.is_le(need,quota) == True{} : Bool}
  {same_lane(need,Nat.mod(occupied,1n+quota)) ==
    Nat.is_eq(need,Nat.mod(occupied,1n+quota)) : Bool}
