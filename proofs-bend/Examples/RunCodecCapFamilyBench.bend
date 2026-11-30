import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecReachability.bend as Fixture

def sample_size() -> Nat:
  36n

type Probe is Data:
  Probe{board: Word(200n), id: Digits.Number}

def prepend_sample(board: Maybe<&2, Word(200n)>, rest: +List<Word(200n)>) -> +List<Word(200n)>:
  match board:
    case Some{word}: Con{word, rest}
    case None{}: rest

# Identical boards in both formats, selected by evenly spaced structural IDs.
def sample_spaced(+left: Nat, +base: Wide.Codec<Fixture.full_key()>) -> +List<Word(200n)>:
  match left:
    case 0n: []
    case 1n+k:
      +id : Digits.Number = Digits.NumberDigit{0n, Digits.single(Nat.mul(2500n, 1n+k))}
      prepend_sample(Wide.decode(Fixture.full_key(), base, id), sample_spaced(k, base))

# Start with a retained structural neighbor, then use nearby retained
# IDs to keep the workload identical and avoid excluded input boards.
def sample_family_ids(+left: Nat, +family: Filter.Codec<Fixture.full_key()>, +origin: Digits.Number) -> +List<Word(200n)>:
  match left:
    case 0n: []
    case 1n+k:
      +id = Digits.add(origin, Digits.from_nat(k))
      prepend_sample(Filter.decode(Fixture.full_key(), family, id), sample_family_ids(k, family, origin))

def sample_at(family: Filter.Codec<Fixture.full_key()>, id: Maybe<&2, Digits.Number>) -> +List<Word(200n)>:
  match id:
    case None{}: []
    case Some{value}: sample_family_ids(sample_size(), family, value)

def choose_near(+family: Filter.Codec<Fixture.full_key()>, board: Maybe<&2, Word(200n)>) -> +List<Word(200n)>:
  match board:
    case None{}: []
    case Some{word}: sample_at(family, Filter.encode(Fixture.full_key(), family, word))

def shift_raw(base: Wide.Codec<Fixture.full_key()>, family: Filter.Codec<Fixture.full_key()>,
  origin: Maybe<&2, Digits.Number>) -> +List<Word(200n)>:
  match origin:
    case None{}: []
    case Some{id}:
      choose_near(family, Wide.decode(Fixture.full_key(), base, Digits.add(id, Digits.from_nat(10n))))

def sample_near(+base: Wide.Codec<Fixture.full_key()>, anchor: Word(200n), family: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> +List<Word(200n)>:
  match family:
    case None{}: []
    case Some{plan}: shift_raw(base, plan, Wide.encode(Fixture.full_key(), base, anchor))

def inputs(+base: Wide.Codec<Fixture.full_key()>, workload: String) -> +List<Word(200n)>:
  match workload:
    case "spaced": sample_spaced(sample_size(), base)
    case "nearby":
      sample_near(base, Fixture.pack_columns(10n, Cells.columns(Fixture.full_target_o_lift())),
        Filter.prepare_family(Fixture.full_key(), Some{base}))
    case "split-nearby":
      sample_near(base, Fixture.pack_columns(10n, Cells.columns(Fixture.split_right_gap())),
        Filter.prepare_mixed(Fixture.full_key(), Some{base}))
    case _: []

def save_probe(board: Word(200n), id: Maybe<&2, Digits.Number>, rest: +List<Probe>) -> +List<Probe>:
  match id:
    case None{}: rest
    case Some{value}: Con{Probe{board, value}, rest}

def encode_all(+codec: Filter.Codec<Fixture.full_key()>, boards: +List<Word(200n)>) -> +List<Probe>:
  match boards:
    case Nil{}: []
    case Con{+head, tail}:
      save_probe(head, Filter.encode(Fixture.full_key(), codec, head), encode_all(codec, tail))

def matches(expected: Word(200n), actual: Maybe<&2, Word(200n)>) -> Nat:
  match actual:
    case Some{word}: Bool.pick(Nat, Cmp.is_eq(Word.cmp(200n, expected, word)), 1n, 0n)
    case None{}: 0n

def decode_all(+codec: Filter.Codec<Fixture.full_key()>, probes: +List<Probe>) -> Nat:
  match probes:
    case Nil{}: 0n
    case Con{Probe{board, id}, rest}:
      Nat.add(matches(board, Filter.decode(Fixture.full_key(), codec, id)), decode_all(codec, rest))

def report(+build_ms: Nat, +encode_ms: Nat, decode_start: Nat, verified: Nat, exact: Bool) -> IO(Unit):
  match exact:
    case False{}: IO.die(Unit, 1, "Benchmark failed to round-trip all input boards")
    case True{}:
      do IO<Unit>:
        finish : Nat <- IO.now()
        IO.print(String.concat(["boards=", Nat.show(verified), " build_ms=", Nat.show(build_ms),
          " encode_ms=", Nat.show(encode_ms), " decode_ms=", Nat.show(Nat.sub(finish, decode_start))]))

def after_decode(build_ms: Nat, encode_ms: Nat, decode_start: Nat, +verified: Nat) -> IO(Unit):
  report(build_ms, encode_ms, decode_start, verified, Nat.is_eq(verified, sample_size()))

def after_encode(+codec: Filter.Codec<Fixture.full_key()>, +build_ms: Nat, +encode_start: Nat,
  probes: +List<Probe>) -> IO(Unit):
  do IO<Unit>:
    +decode_start : Nat <- IO.now()
    after_decode(build_ms, Nat.sub(decode_start, encode_start), decode_start, decode_all(codec, probes))

def run_workload(+codec: Filter.Codec<Fixture.full_key()>, +build_ms: Nat, boards: +List<Word(200n)>) -> IO(Unit):
  do IO<Unit>:
    encode_start : Nat <- IO.now()
    after_encode(codec, build_ms, encode_start, encode_all(codec, boards))

def after_prepare(+base: Wide.Codec<Fixture.full_key()>, +start: Nat, plan: Maybe<&2, Filter.Codec<Fixture.full_key()>>, workload: String) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "Benchmark could not build its filter")
    case Some{codec}:
      do IO<Unit>:
        built : Nat <- IO.now()
        run_workload(codec, Nat.sub(built, start), inputs(base, workload))

def handle_base(start: Nat, base: Maybe<&2, Wide.Codec<Fixture.full_key()>>, mode: String, workload: String) -> IO(Unit):
  match base mode:
    case None{} _: IO.die(Unit, 1, "Benchmark could not build the structural plan")
    case Some{+codec} "structural": after_prepare(codec, start, Some{Filter.Structural{codec}}, workload)
    case Some{+codec} "family": after_prepare(codec, start, Filter.prepare_family(Fixture.full_key(), Some{codec}), workload)
    case Some{+codec} "mixed": after_prepare(codec, start, Filter.prepare_mixed(Fixture.full_key(), Some{codec}), workload)
    case Some{_} _: IO.die(Unit, 1, "Use structural, family, or mixed")

def measure(mode: String, workload: String) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    handle_base(start, Wide.compile(Fixture.full_key()), mode, workload)

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{mode, Con{workload, Nil{}}}}: measure(mode, workload)
    case Con{exe, Con{mode, Nil{}}}: measure(mode, "spaced")
    case _: IO.die(Unit, 1, "Use a codec mode with spaced, nearby, or split-nearby")

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => run(args))
