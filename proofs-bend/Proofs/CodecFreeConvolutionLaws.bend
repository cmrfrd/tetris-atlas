import Base
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecRowSweep.bend as Sweep
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowWordListLaws.bend as Words
import ./CodecWeightedPascalLaws.bend as Pascal

# 380. Residue convolution of physical row choices

def lanes(radix: Residue.Radix) -> +List<Nat>:
  match radix:
    case Residue.Mod1{}: [0n]
    case Residue.Mod2{}: [0n,1n]
    case Residue.Mod4{}: [0n,1n,2n,3n]

def row_residue(+modulus: Nat,target: Nat,source: Nat) -> Nat:
  Nat.mod(Nat.sub(Nat.add(modulus,target),source),modulus)

type Terms is Data:
  Terms{modulus: Nat, target: Nat, source: Free.Bins<Nat>, weights: Free.Bins<Nat>}

def term(terms: Terms,+prior: Nat) -> Nat:
  Terms{modulus,target,source,weights} = terms
  Nat.mul(Free.bin(~Nat,row_residue(modulus,target,prior),weights),Free.bin(~Nat,prior,source))

# Guarantees: for each supported modulus, the native convolution sums the exact source-lane products with the corresponding rotated row weights.
# Why it matters: the row scan cannot swap residue lanes while preserving the total count.
law codec_free_convolve_residue_lanes:
  for +radix: Residue.Radix
  for +target: Nat
  for +source: Free.Bins<Nat>
  for +weights: Free.Bins<Nat>
  for supported: {Nat.is_le(target,Residue.quota(radix)) == True{} : Bool}
  -modulus : Nat = 1n+Residue.quota(radix)
  {Free.bin(~Nat,target,Free.convolve(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,modulus,source,weights,0n)) ==
    Sum.sum(~Nat,~Terms,~(inputs => lane => term(inputs,lane)),lanes(radix),Terms{modulus,target,source,weights}) : Nat}

type Rows is Data:
  Rows{suffix: Nat, modulus: Nat, target: Nat, source: Free.Bins<Nat>, row: Free.Row}

def labelled(terms: Rows,+prior: Nat) -> Nat:
  Rows{+suffix,+modulus,target,source,row} = terms
  +query : Physical.Query = Physical.Query{1n+suffix,modulus,row_residue(modulus,target,prior),row}
  Nat.mul(Sum.sum(~Words.Bits(),~Pascal.Position<Physical.Query>,
    ~Pascal.score(~Physical.Query,~(q => filled => Physical.choices(q,filled))),Words.words(suffix),Pascal.Position{suffix,0n,query}),
    Free.bin(~Nat,prior,source))

def started_bin(target: Nat,totals: Free.Totals<Nat>) -> Nat:
  Free.Totals{_,source} = totals
  Free.bin(~Nat,target,source)

# Guarantees: each production update's started population uses the labelled row count for each prior remainder.
# Why it matters: this supplies the physical transfer once the input bins represent the previously built histories.
law codec_free_advance_physical_lanes:
  for +radix: Residue.Radix
  for +target: Nat
  for +suffix: Nat
  for +row: Free.Row
  for +leading: Bool
  for +source: Free.Bins<Nat>
  for supported: {Nat.is_le(target,Residue.quota(radix)) == True{} : Bool}
  -modulus : Nat = 1n+Residue.quota(radix)
  -state : Free.Totals<Nat> = Free.Totals{leading,source}
  {started_bin(target,Free.advance(~Nat,~Sweep.scalar_add,~Sweep.scalar_scale,suffix,modulus,row,state,0n,1n)) ==
    Sum.sum(~Nat,~Rows,~(inputs => lane => labelled(inputs,lane)),lanes(radix),
      Rows{suffix,modulus,target,Free.admit_leading(~Nat,~Sweep.scalar_add,leading,source,1n),row}) : Nat}

# Guarantees: the selected row lane is precisely the set of cell counts whose addition reaches the destination residue.
# Why it matters: each finite source-lane product can be interpreted directly as extending actual partial rows.
law codec_free_convolve_row_selection:
  for +quota: Nat
  for +target: Nat
  for +prior: Nat
  for +cells: Nat
  for width: {Nat.is_le(quota,3n) == True{} : Bool}
  for target_ok: {Nat.is_le(target,quota) == True{} : Bool}
  for prior_ok: {Nat.is_le(prior,quota) == True{} : Bool}
  -modulus : Nat = 1n+quota
  {Physical.same_lane(row_residue(modulus,target,prior),Nat.mod(cells,modulus)) ==
    Nat.is_eq(target,Nat.mod(Nat.add(prior,cells),modulus)) : Bool}
