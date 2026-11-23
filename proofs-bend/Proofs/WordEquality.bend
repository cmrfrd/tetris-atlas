import Base

# Guarantees: equal tails stay equal when prefixed with the same bit, at every width.
# Why it matters: word induction can reuse constructor congruence without repeating its type/lambda scaffold.
law cons:
  for -n: Nat
  for -head: Bool
  for -a: Word(n)
  for -b: Word(n)
  for e: {a == b : Word(n)}
  {WCon{head,a} == WCon{head,b} : Word(1n+n)}

def cons(n,head,a,b,e):
  Equal.cong(Word(n),Word(1n+n),value => WCon{head,value},a,b,e)

# Guarantees: equal 32-bit payloads yield equal U32 wrappers.
# Why it matters: bit-vector proofs can lift their established equality into the game word type directly.
law u32:
  for -a: Word(32n)
  for -b: Word(32n)
  for e: {a == b : Word(32n)}
  {U32{a} == U32{b} : U32}

def u32(a,b,e):
  Equal.cong(Word(32n),U32,value => U32{value},a,b,e)
