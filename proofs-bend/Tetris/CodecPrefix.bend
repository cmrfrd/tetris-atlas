# A prefix entry caches the skipped zero-branch counts and the remaining
# decision table. A bank of these entries can replace the first k branches.
import Base
import ./BoardCodec.bend as C

type Jump<-length: Nat> is Data:
  At{base: Nat, suffix: C.Table<length>}

def base(-n: Nat, entry: Jump<n>) -> Nat:
  At{before, table} = entry
  before

def suffix(-n: Nat, entry: Jump<n>) -> C.Table<n>:
  At{before, table} = entry
  table

def shift(-n: Nat, skipped: Nat, entry: Jump<n>) -> Jump<n>:
  At{before, table} = entry
  At{Nat.add(skipped, before), table}

def join(prefix_count: Nat, -rest: Nat, prefix: Word(prefix_count), tail: Word(rest)) ->
  Word(Nat.add(prefix_count, rest)):
  match prefix_count prefix:
    case 0n WNil{}: tail
    case 1n+p WCon{bit, more}: WCon{bit, join(p, rest, more, tail)}

def entry(+prefix_count: Nat, +rest: Nat, table: C.Table<Nat.add(prefix_count, rest)>, prefix: Word(prefix_count)) -> Jump<rest>:
  match prefix_count table prefix:
    case 0n table WNil{}: At{0n, table}
    case 1n+p C.Table{total, C.Fork{zero, one}} WCon{False{}, tail}: entry(p, rest, zero, tail)
    case 1n+p C.Table{total, C.Fork{zero, one}} WCon{True{}, tail}:
      shift(rest, C.count(Nat.add(p, rest), zero), entry(p, rest, one, tail))

def rank_tail(+n: Nat, jump: Jump<n>, tail: Word(n)) -> Maybe<&2, Nat>:
  At{before, table} = jump
  C.offset(before, C.rank(n, table, tail))

# Denotation of skipped levels. Their decisions do not affect the suffix
# language, but each omitted bit doubles the number of complete words.
def repeat(+p: Nat, +n: Nat, +table: C.Table<n>) -> C.Table<Nat.add(p, n)>:
  match p:
    case 0n: table
    case 1n+k:
      +same = repeat(k, n, table)
      C.fork(Nat.add(k, n), same, same)

def copies(p: Nat, count: Nat) -> Nat:
  match p:
    case 0n: count
    case 1n+k:
      +half = copies(k, count)
      Nat.add(half, half)

def repeated_base(+p: Nat, +count: Nat, prefix: Word(p)) -> Nat:
  match p prefix:
    case 0n WNil{}: 0n
    case 1n+k WCon{False{}, tail}: repeated_base(k, count, tail)
    case 1n+k WCon{True{}, tail}: Nat.add(copies(k, count), repeated_base(k, count, tail))
