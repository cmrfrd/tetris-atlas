import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecReachability.bend as Fixture
import ./CodecCapGapFamily.bend as Family

def same_rank(id: Digits.Number, ranked: Maybe<&2, Digits.Number>) -> Bool:
  match ranked:
    case Some{value}: Cmp.is_eq(Digits.cmp(id, value))
    case None{}: False{}

def accepted(+codec: Filter.Codec<Fixture.full_key()>, id: Digits.Number, board: Maybe<&2, Word(200n)>) -> Bool:
  match board:
    case Some{word}: same_rank(id, Filter.encode(Fixture.full_key(), codec, word))
    case None{}: False{}

def round_trip(+codec: Filter.Codec<Fixture.full_key()>, +id: Digits.Number) -> Bool:
  accepted(codec, id, Filter.decode(Fixture.full_key(), codec, id))

def missing_rank(rank: Maybe<&2, Digits.Number>) -> Bool:
  match rank:
    case None{}: True{}
    case _: False{}

def missing_word(word: Maybe<&2, Word(200n)>) -> Bool:
  match word:
    case None{}: True{}
    case _: False{}

def report(old_count: Digits.Number, new_count: Digits.Number, pass: Bool) -> IO(Unit):
  match pass:
    case True{}:
      IO.print(String.concat(["original=", Digits.show(old_count), " compact=", Digits.show(new_count)]))
    case False{}: IO.die(Unit, 1, "Full-height filtered round-trip check failed")

def check_ids(+codec: Filter.Codec<Fixture.full_key()>, +old_count: Digits.Number, old_witness: Maybe<&2, Digits.Number>) -> IO(Unit):
  match old_witness:
    case None{}: IO.die(Unit, 1, "The old codec must accept the control")
    case Some{+witness}:
      +key = Fixture.full_key()
      +size = Filter.capacity(key, codec)
      +one = Digits.from_nat(1n)
      +last = Digits.subtract(size, one, 0n)
      +exact_drop = Cmp.is_eq(Digits.cmp(Digits.add(size, Digits.from_nat(3672n)), old_count))
      +reject = missing_rank(Filter.encode(key, codec, Fixture.full_word()))
      +outside = missing_word(Filter.decode(key, codec, size))
      report(old_count, size, Bool.and(exact_drop, Bool.and(reject, Bool.and(outside,
        Bool.and(round_trip(codec, Digits.NumberZero{}), Bool.and(round_trip(codec, one),
         Bool.and(round_trip(codec, Digits.subtract(witness, one, 0n)),
          Bool.and(round_trip(codec, witness), Bool.and(round_trip(codec, Digits.add(witness, one)), round_trip(codec, last))))))))))

def check_codec(+old: Wide.Codec<Fixture.full_key()>, new: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> IO(Unit):
  match new:
    case None{}: IO.die(Unit, 1, "Failed to prepare the filtered key")
    case Some{codec}: check_ids(codec, Wide.capacity(Fixture.full_key(), old), Wide.encode(Fixture.full_key(), old, Fixture.full_word()))

def prepare(old: Maybe<&2, Wide.Codec<Fixture.full_key()>>) -> IO(Unit):
  match old:
    case None{}: IO.die(Unit, 1, "Failed to prepare the original key")
    case Some{+base}: check_codec(base, Filter.prepare(Fixture.full_key(), Some{base}))

def family_result(pass: Bool) -> IO(Unit):
  match pass:
    case True{}: IO.print("3672 structural candidates rejected")
    case False{}: IO.die(Unit, 1, "Candidate family count or acceptance disagrees")

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"audit", rest}}: family_result(Nat.is_eq(Family.solid_columns(10n, True{}), 3672n))
    case _:
      do IO<Unit>:
        family_result(Nat.is_eq(Family.solid_columns(10n, False{}), 3672n))
        prepare(Wide.compile(Fixture.full_key()))

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => run(args))
