import Base
import ../Tetris/CodecFreeRows.bend as Free
import ./CodecFiniteSumLaws.bend as Finite

# 336. Dense coefficients for a finite population of slots

def count(+at: Nat,items: +List<Nat>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Free.flag(Nat.is_eq(head,at)),count(at,tail))

def coefficients(length: Nat,+at: Nat,+items: +List<Nat>) -> +List<Nat>:
  match length:
    case 0n: []
    case 1n+k: Con{count(at,items),coefficients(k,1n+at,items)}

def InRange(+length: Nat,items: +List<Nat>) -> Type:
  match items:
    case Nil{}: Unit
    case Con{head,tail}: {Nat.is_le(1n+head,length) == True{} : Bool} & InRange(length,tail)

def dot(~C: Data,~weight: C -> Nat -> Nat,values: +List<Nat>,+at: Nat,+context: C) -> Nat:
  match values:
    case Nil{}: 0n
    case Con{head,tail}: Nat.add(Nat.mul(weight(context,at),head),dot(~C,~weight,tail,1n+at,context))

# Guarantees: the weighted sum of a bounded list of slot occurrences equals its dense dot product, including repeated indices.
# Why it matters: every concrete row history contributes once and equal projected slots share just one matrix weight.
law codec_slot_population_dot_exact:
  for ~C: Data
  for ~weight: C -> Nat -> Nat
  for +context: C
  for +length: Nat
  for +items: +List<Nat>
  for fits: InRange(length,items)
  {dot(~C,~weight,coefficients(length,0n,items),0n,context) ==
    Finite.sum(~Nat,~C,~weight,items,context) : Nat}
