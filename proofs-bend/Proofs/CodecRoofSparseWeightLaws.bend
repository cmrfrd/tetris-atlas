import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./CodecRoofDot.bend as Dot
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofSpectrumShapeLaws.bend as Shape
import ./CodecRoofTermSelectLaws.bend as Sparse
import ./CodecRoofTermsLaws.bend as Terms

# 260. Physical weighted sums of paired sparse roof spectra

type Query<-D: Data> is Data:
  Query{source: D,model: Polynomial.Polynomial,area: Nat,cap: Nat,modulus: Nat}

def cap(~D: Data,query: Query<D>) -> Nat:
  Query{_,_,_,limit,_} = query
  limit

def bin(~D: Data,~count: Dot.Labels(~D),+query: Query<D>,+holes: Nat,+odd: Bool) -> Nat:
  Query{source,_,_,_,_} = query
  count(source,holes,odd)

def model(~D: Data,query: Query<D>) -> Polynomial.Polynomial:
  Query{_,lower,_,_,_} = query
  lower

def area(~D: Data,query: Query<D>) -> Nat:
  Query{_,_,cells,_,_} = query
  cells

def modulus(~D: Data,query: Query<D>) -> Nat:
  Query{_,_,_,_,m} = query
  m

def weight(~D: Data,+query: Query<D>,+holes: Nat,+odd: Bool) -> Nat:
  +cells = area(~D,query)
  Budget.every(model(~D,query),cells,cells,0n,holes,Terms.parity(odd),cap(~D,query),modulus(~D,query))

def term_sum(~D: Data,~mass: Digits.Number -> Nat,+query: Query<D>,terms: +List<Band.Upper>) -> Nat:
  Budget.total(~mass,model(~D,query),area(~D,query),cap(~D,query),modulus(~D,query),terms)

def readout(~D: Data,~count: Dot.Labels(~D),+query: Query<D>,remaining: Nat,holes: Nat,prior: Nat) -> Nat:
  Dot.readout(~Query<D>,~bin(~D,~count),~weight(~D),query,remaining,holes,prior)

def Held(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),~query: Query<D>,~spectrum: Merge.Spectrum) -> Type:
  @+holes: Nat -> @+odd: Bool -> @+within: {Nat.is_le(holes,Terms.max_holes(cap(~D,query))) == True{} : Bool} ->
    Sparse.BinMass(~mass,holes,odd,bin(~D,~count,query,holes,odd),spectrum)

def Agrees(~D: Data,~mass: Digits.Number -> Nat,~count: Dot.Labels(~D),+query: Query<D>,spectrum: Merge.Spectrum) -> Data:
  match spectrum:
    case Merge.Cutoff{_,_}: Unit
    case Merge.Closed{terms,_,_}:
      {term_sum(~D,~mass,query,terms) ==
        readout(~D,~count,query,1n+Terms.max_holes(cap(~D,query)),0n,0n) : Nat}

# Guarantees: for a native paired spectrum with exact label lookups, the sparse term sum equals the complete weighted readout.
# Why it matters: omitted zero terms and the native label order preserve the physical total for any upper population.
law codec_roof_sparse_weighted_readout:
  for ~D: Data
  for ~mass: Digits.Number -> Nat
  for ~count: Dot.Labels(~D)
  for ~query: Query<D>
  for ~actual: Merge.Spectrum
  for ~known: Held(~D,~mass,~count,~query,~actual)
  for +zero: {mass(Digits.NumberZero{}) == 0n : Nat}
  for spectrum: Merge.Spectrum
  for same: {actual == spectrum : Merge.Spectrum}
  for shaped: Shape.Shape(cap(~D,query),spectrum)
  Agrees(~D,~mass,~count,query,spectrum)
