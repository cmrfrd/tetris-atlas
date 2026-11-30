import Base
import ../Tetris/CodecArithmetic.bend as Arithmetic
import ../Tetris/CodecCapGap.bend as Gap
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide

def key() -> Catalog.Key:
  Catalog.CodecKey{Catalog.Dimensions{10n, 20n}, 20n, 1n}

def candidate(y: Nat) -> Nat:
  Nat.mul(Gap.placements(10n), Arithmetic.lookup(Arithmetic.count_only(8n, y), True{}, True{}))

def report(plan: Maybe<&2, Wide.Codec<key()>>) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "Could not compile the one-hole key")
    case Some{plan}:
      +total = Wide.capacity(key(), plan)
      +cut = Nat.add(candidate(16n), Nat.add(candidate(17n), candidate(18n)))
      IO.print(String.concat(["raw=", Digits.show(total), " candidate=", Nat.show(cut),
        " projected=", Digits.show(Filter.subtract_count(total, cut))]))

def main() -> IO(Unit):
  report(Wide.compile(key()))
