# Native probes for two standard-width roots. Pass an argument for height 20.
import Base
import ./RunCodecHoleFree.bend as Probe
import ../Tetris/CodecArithmetic.bend as A

def round_trip(+bits: Nat, cursor: A.Cursor, index: Nat, selected: Maybe<&2, Word(bits)>) -> Bool:
  match selected:
    case None{}: False{}
    case Some{word}: Probe.matches_rank(index, A.rank(bits, cursor, word))

def check_id(+bits: Nat, +cursor: A.Cursor, +index: Nat) -> Bool:
  round_trip(bits, cursor, index, A.select(bits, cursor, index))

def sample(+bits: Nat, +cursor: A.Cursor, +expected: Nat) -> Bool:
  Bool.and(Nat.is_eq(A.count(bits, cursor), expected),
    Bool.and(check_id(bits, cursor, 0n),
      Bool.and(check_id(bits, cursor, Nat.sub(expected, 1n)), Probe.outside(bits, A.select(bits, cursor, expected)))))

def report(ok: Bool, count: String) -> IO(Unit):
  match ok:
    case False{}:
      do IO<Unit>:
        IO.print_err("arithmetic codec count or ID probe failed")
        IO.exit(1)
    case True{}: IO.print(count)

def run(tall: Bool) -> IO(Unit):
  match tall:
    case False{}: report(sample(40n, A.initial(10n, 4n), 4358525n), "10x4: 4358525 IDs")
    case True{}: report(sample(200n, A.initial(10n, 20n), Nat.add(Nat.mul(32199n, 100000000n), 40489101n)), "10x20: 3219940489101 IDs")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    run(Nat.is_lt(1n, List.length(&1, String, args)))
