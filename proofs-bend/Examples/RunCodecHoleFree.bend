# Native probes for two standard-width roots. Pass an argument for height 20.
import Base
import ../Tetris/BoardCodec.bend as C
import ../Tetris/CodecHoleFree.bend as H

def matches_rank(expected: Nat, result: Maybe<&2, Nat>) -> Bool:
  match result:
    case None{}: False{}
    case Some{index}: Nat.is_eq(expected, index)

def round_trip(+bits: Nat, +table: C.Table<bits>, index: Nat, selected: Maybe<&2, Word(bits)>) -> Bool:
  match selected:
    case None{}: False{}
    case Some{word}: matches_rank(index, C.rank(bits, table, word))

def outside(-bits: Nat, selected: Maybe<&2, Word(bits)>) -> Bool:
  match selected:
    case None{}: True{}
    case Some{word}: False{}

def check_id(+bits: Nat, +table: C.Table<bits>, +index: Nat) -> Bool:
  round_trip(bits, table, index, C.select(bits, table, index))

def sample(+bits: Nat, +table: C.Table<bits>, +expected: Nat) -> Bool:
  Bool.and(Nat.is_eq(C.count(bits, table), expected),
    Bool.and(check_id(bits, table, 0n),
      Bool.and(check_id(bits, table, Nat.sub(expected, 1n)), outside(bits, C.select(bits, table, expected)))))

def report(ok: Bool, count: String) -> IO(Unit):
  match ok:
    case False{}:
      do IO<Unit>:
        IO.print_err("hole-free codec count or ID probe failed")
        IO.exit(1)
    case True{}: IO.print(count)

def run(tall: Bool) -> IO(Unit):
  match tall:
    case False{}: report(sample(40n, H.build(10n, 4n), 4358525n), "10x4: 4358525 IDs")
    case True{}: report(sample(200n, H.build(10n, 20n), Nat.add(Nat.mul(32199n, 100000000n), 40489101n)), "10x20: 3219940489101 IDs")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(Nat.is_lt(1n, List.length(&1, String, args)))
