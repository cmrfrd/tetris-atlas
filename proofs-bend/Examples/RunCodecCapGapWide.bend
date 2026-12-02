import Base
import ../Tetris/Cells.bend as Cells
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

def check_ids(+codec: Filter.Codec<Fixture.full_key()>, +old_count: Digits.Number, +removed: Nat, old_witness: Maybe<&2, Digits.Number>) -> IO(Unit):
  match old_witness:
    case None{}: IO.die(Unit, 1, "The old codec must accept the control")
    case Some{+witness}:
      +key = Fixture.full_key()
      +size = Filter.capacity(key, codec)
      +one = Digits.from_nat(1n)
      +last = Digits.subtract(size, one, 0n)
      +exact_drop = Cmp.is_eq(Digits.cmp(Digits.add(size, Digits.from_nat(removed)), old_count))
      +reject = missing_rank(Filter.encode(key, codec, Fixture.full_word()))
      +outside = missing_word(Filter.decode(key, codec, size))
      +malformed = missing_word(Filter.decode(key, codec, Digits.NumberDigit{0n, Digits.NumberZero{}}))
      +guard = Bool.and(outside, malformed)
      report(old_count, size, Bool.and(exact_drop, Bool.and(reject, Bool.and(guard,
        Bool.and(round_trip(codec, Digits.NumberZero{}), Bool.and(round_trip(codec, one),
         Bool.and(round_trip(codec, Digits.subtract(witness, one, 0n)),
          Bool.and(round_trip(codec, witness), Bool.and(round_trip(codec, Digits.add(witness, one)), round_trip(codec, last))))))))))

def check_codec(+old: Wide.Codec<Fixture.full_key()>, removed: Nat, new: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> IO(Unit):
  match new:
    case None{}: IO.die(Unit, 1, "Failed to prepare the filtered key")
    case Some{codec}: check_ids(codec, Wide.capacity(Fixture.full_key(), old), removed, Wide.encode(Fixture.full_key(), old, Fixture.full_word()))

def family_count() -> Nat:
  Nat.add(Nat.mul(7883n, 1000000000n), 601840072n)

def check_family_rejection(old: Wide.Codec<Fixture.full_key()>, codec: Filter.Codec<Fixture.full_key()>, rejected: Bool) -> IO(Unit):
  match rejected:
    case False{}: IO.die(Unit, 1, "Counted family format admitted the lifted-cap control")
    case True{}: check_codec(old, family_count(), Some{codec})

def check_family(+old: Wide.Codec<Fixture.full_key()>, new: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> IO(Unit):
  match new:
    case None{}: IO.die(Unit, 1, "Failed to prepare the counted family format")
    case Some{+codec}:
      +word = Fixture.pack_columns(10n, Cells.columns(Fixture.full_target_o_lift()))
      +key = Fixture.full_key()
      check_family_rejection(old, codec, missing_rank(Filter.encode(key, codec, word)))

def excludes_structural(+codec: Filter.Codec<Fixture.full_key()>, +base: Wide.Codec<Fixture.full_key()>,
  +board: Word(200n)) -> Bool:
  Bool.and(Bool.not(missing_rank(Wide.encode(Fixture.full_key(), base, board))),
    missing_rank(Filter.encode(Fixture.full_key(), codec, board)))

def mixed_checked(+base: Wide.Codec<Fixture.full_key()>, codec: Filter.Codec<Fixture.full_key()>, valid: Bool) -> IO(Unit):
  match valid:
    case False{}: IO.die(Unit, 1, "Mixed format failed to exclude one of the split-hole controls")
    case True{}: check_codec(base, Nat.double(family_count()), Some{codec})

def check_mixed(+base: Wide.Codec<Fixture.full_key()>, filtered: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> IO(Unit):
  match filtered:
    case None{}: IO.die(Unit, 1, "Failed to prepare the mixed format")
    case Some{+codec}:
      mixed_checked(base, codec,
        Bool.and(excludes_structural(codec, base, Fixture.pack_columns(10n, Cells.columns(Fixture.split_right_gap()))),
          excludes_structural(codec, base, Fixture.pack_columns(10n, Cells.columns(Fixture.split_left_gap())))))

def prepare_mixed(base: Maybe<&2, Wide.Codec<Fixture.full_key()>>) -> IO(Unit):
  match base:
    case None{}: IO.die(Unit, 1, "Failed to prepare the original key")
    case Some{+codec}: check_mixed(codec, Filter.compile_mixed(Fixture.full_key()))

def prepare(old: Maybe<&2, Wide.Codec<Fixture.full_key()>>, family: Bool) -> IO(Unit):
  match old family:
    case None{} _: IO.die(Unit, 1, "Failed to prepare the original key")
    case Some{+base} False{}: check_codec(base, 3672n, Filter.compile(Fixture.full_key()))
    case Some{+base} True{}: check_family(base, Filter.compile_family(Fixture.full_key()))

def family_result(pass: Bool) -> IO(Unit):
  match pass:
    case True{}: IO.print("3672 structural candidates rejected")
    case False{}: IO.die(Unit, 1, "Candidate family count or acceptance disagrees")

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"audit", rest}}: family_result(Nat.is_eq(Family.solid_columns(10n, True{}), 3672n))
    case Con{exe, Con{"family", rest}}: prepare(Wide.compile(Fixture.full_key()), True{})
    case Con{exe, Con{"mixed", rest}}: prepare_mixed(Wide.compile(Fixture.full_key()))
    case _:
      do IO<Unit>:
        family_result(Nat.is_eq(Family.solid_columns(10n, False{}), 3672n))
        prepare(Wide.compile(Fixture.full_key()), False{})

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => run(args))
