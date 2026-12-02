import Base
import ../Tetris/Cells.bend as Cells
import ./CodecBinomialLaws.bend as Binomial
import ./CodecFiniteSumLaws.bend as Sum
import ./CodecRowWordListLaws.bend as Words

# 378. Weighted Pascal expansion of binary choices

def grouped(~C: Data,~weight: C -> Nat -> Nat,spare: Nat,+picked: Nat,+filled: Nat,+context: C) -> Nat:
  match spare:
    case 0n: Nat.mul(weight(context,filled),Binomial.choices(picked,0n))
    case 1n++k:
      Nat.add(Nat.mul(weight(context,filled),Binomial.choices(picked,1n+k)),
        grouped(~C,~weight,k,1n+picked,1n+filled,context))

def binary(~C: Data,~weight: C -> Nat -> Nat,left: Nat,+filled: Nat,+context: C) -> Nat:
  match left:
    case 0n: weight(context,filled)
    case 1n++k:
      Nat.add(binary(~C,~weight,k,filled,context),binary(~C,~weight,k,1n+filled,context))

# Guarantees: weighting each quota by its Pascal multiplicity gives the exact sum over all binary fillings.
# Why it matters: a grouped transfer by occupied-cell count can be related to physical rows using any score of their population.
law codec_weighted_pascal_binary:
  for ~C: Data
  for ~weight: C -> Nat -> Nat
  for +free: Nat
  for +filled: Nat
  for +context: C
  {grouped(~C,~weight,free,0n,filled,context) == binary(~C,~weight,free,filled,context) : Nat}

type Position<-C: Data> is Data:
  Position{width: Nat, filled: Nat, context: C}

def score(~C: Data,~weight: C -> Nat -> Nat,position: Position<C>,bits: Words.Bits()) -> Nat:
  Position{+width,filled,context} = position
  weight(context,Nat.add(Cells.count(width,Words.read(width,bits)),filled))

# Guarantees: the weighted groups count the same physical bit words as direct enumeration.
# Why it matters: the actual unrestricted row coefficients can use the same labelled rows as the tracked sweep.
law codec_weighted_pascal_words:
  for ~C: Data
  for ~weight: C -> Nat -> Nat
  for +free: Nat
  for +filled: Nat
  for +context: C
  {grouped(~C,~weight,free,0n,filled,context) ==
    Sum.sum(~Words.Bits(),~Position<C>,~score(~C,~weight),Words.words(free),Position{free,filled,context}) : Nat}
