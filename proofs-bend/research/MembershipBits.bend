# Untrusted producer prefilter. A possible hit still requires exact SQL.
import Base

def hash.a(words: List<&2, U32>, seed: U32) -> U32:
  match words:
    case Nil{}: seed
    case Con{word, tail}: hash.a(tail, U32.mul(U32.xor(seed, word), 16777619))

def hash.b(+a: U32) -> U32 & U32:
  +b = U32.mul(U32.xor(a, U32.shrn(a, 16n)), 2146121005)
  +c = U32.mul(U32.xor(b, U32.shrn(b, 15n)), 2221713035)
  (a, U32.or(U32.xor(c, U32.shrn(c, 16n)), 1))

def bit.read(pair: Array<U32> & U32, mask: U32) -> Array<U32> & Bool:
  (bits, word) = pair
  (bits, U32.is_ne(U32.and(word, mask), 0))

def bit(bits: Array<U32>, +position: U32) -> Array<U32> & Bool:
  bit.read(Array.get(U32, bits, U32.shrn(position, 5n)), U32.shln(1, U32.to_nat(U32.and(position, 31))))

def probe.next(pair: Array<U32> & Bool, next: Array<U32> -> Array<U32> & Bool) -> Array<U32> & Bool:
  match pair:
    case (bits, False{}): (bits, False{})
    case (bits, True{}): next(bits)

def probe(left: Nat, bits: Array<U32>, +a: U32, +b: U32) -> Array<U32> & Bool:
  match left:
    case 0n: (bits, True{})
    case 1n+p:
      probe.next(bit(bits, U32.and(a, 16777215)), remaining => probe(p, remaining, U32.add(a, b), b))

def hashed(pair: U32 & U32, bits: Array<U32>) -> Array<U32> & Bool:
  (a, b) = pair
  probe(4n, bits, a, b)

def contains(bits: Array<U32>, words: List<&2, U32>) -> Array<U32> & Bool:
  hashed(hash.b(hash.a(words, 2166136261)), bits)

def decode(bytes: List<&2, U32>, bits: Array<U32>, +index: U32) -> Array<U32> & U32:
  match bytes:
    case Nil{}: (bits, index)
    case Con{a, Con{b, Con{c, Con{d, tail}}}}:
      decode(tail, Array.set(U32, bits, index,
        U32.or(a, U32.or(U32.shln(b, 8n), U32.or(U32.shln(c, 16n), U32.shln(d, 24n))))), U32.add(index, 1))
    case _: (bits, 4294967295)
