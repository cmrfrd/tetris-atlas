import Base
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofBoardPairsLaws.bend as Pairs
import ./CodecRoofTermsLaws.bend as Terms

# 227. A single contribution across all reserved roof labels

type LabelWeight is Data:
  LabelWeight{holes: Nat,odd: Bool,amount: Nat}

def pick(here: Nat,odd: Bool,key: LabelWeight) -> Nat:
  LabelWeight{holes,wanted,amount} = key
  Bool.pick(Nat,Bool.and(Nat.is_eq(holes,here),Bool.not(Bool.xor(odd,wanted))),amount,0n)

type PairScan is Data:
  PairScan{prefix: +List<Bool>,bins: Assembly.Bins,area: Nat,cap: Nat,modulus: Nat}

def limit(scan: PairScan) -> Nat:
  PairScan{_,_,_,cap,_} = scan
  Terms.max_holes(cap)

def at(scan: PairScan,holes: Nat,odd: Bool) -> +List<Pairs.BandPair>:
  PairScan{prefix,bins,area,cap,modulus} = scan
  Pairs.label(prefix,bins,area,cap,modulus,holes,odd)

def collect(scan: PairScan,count: Nat,first: Nat,prior: +List<Pairs.BandPair>) -> +List<Pairs.BandPair>:
  PairScan{prefix,bins,area,cap,modulus} = scan
  Pairs.labeled(prefix,bins,area,cap,modulus,count,first,prior)

def At(+scan: PairScan,+target: Pairs.BandPair,+weight: LabelWeight,+holes: Nat,+odd: Bool) -> Data:
  {Pairs.copies(target,at(scan,holes,odd)) == pick(holes,odd,weight) : Nat}

def Exact(+scan: PairScan,+target: Pairs.BandPair,+weight: LabelWeight,count: Nat,+first: Nat) -> Data:
  match count:
    case 0n: Unit
    case 1n+k: Sigma<&2,&2,At(scan,target,weight,first,False{}),_ =>
      Sigma<&2,&2,At(scan,target,weight,first,True{}),_ => Exact(scan,target,weight,k,1n+first)>>

# Guarantees: a target's full pair-list multiplicity is its contribution at its own label, or zero when that label lies outside the reserved scan.
# Why it matters: exact bin counts compose without allowing the same physical pair to reappear under a different hole count or parity.
law codec_roof_reserved_pair_occurrences:
  for +scan: PairScan
  for +target: Pairs.BandPair
  for +wanted: Nat
  for +parity: Bool
  for +amount: Nat
  for exact: Exact(scan,target,LabelWeight{wanted,parity,amount},1n+limit(scan),0n)
  {Pairs.copies(target,collect(scan,1n+limit(scan),0n,[])) == Bool.pick(Nat,Nat.is_le(wanted,limit(scan)),amount,0n) : Nat}
