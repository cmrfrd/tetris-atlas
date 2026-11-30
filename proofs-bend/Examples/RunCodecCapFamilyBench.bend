import Base
import ../Tetris/CodecCapGapWide.bend as Filter
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecReachability.bend as Fixture

type Probe is Data:
  Probe{board: Word(200n), id: Digits.Number}

def prepend_sample(board: Maybe<&2, Word(200n)>, rest: +List<Word(200n)>) -> +List<Word(200n)>:
  match board:
    case Some{word}: Con{word, rest}
    case None{}: rest

# Identical boards in both formats, selected by evenly spaced structural IDs.
def sample(+left: Nat, +base: Wide.Codec<Fixture.full_key()>) -> +List<Word(200n)>:
  match left:
    case 0n: []
    case 1n+k:
      +id : Digits.Number = Digits.NumberDigit{0n, Digits.single(Nat.mul(6500n, 1n+k))}
      prepend_sample(Wide.decode(Fixture.full_key(), base, id), sample(k, base))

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
  report(build_ms, encode_ms, decode_start, verified, Nat.is_eq(verified, 12n))

def after_encode(+codec: Filter.Codec<Fixture.full_key()>, +build_ms: Nat, +encode_start: Nat,
  probes: +List<Probe>) -> IO(Unit):
  do IO<Unit>:
    +decode_start : Nat <- IO.now()
    after_decode(build_ms, Nat.sub(decode_start, encode_start), decode_start, decode_all(codec, probes))

def run_workload(+codec: Filter.Codec<Fixture.full_key()>, +build_ms: Nat, boards: +List<Word(200n)>) -> IO(Unit):
  do IO<Unit>:
    encode_start : Nat <- IO.now()
    after_encode(codec, build_ms, encode_start, encode_all(codec, boards))

def after_prepare(+base: Wide.Codec<Fixture.full_key()>, +start: Nat, plan: Maybe<&2, Filter.Codec<Fixture.full_key()>>) -> IO(Unit):
  match plan:
    case None{}: IO.die(Unit, 1, "Benchmark could not build its filter")
    case Some{codec}:
      do IO<Unit>:
        built : Nat <- IO.now()
        run_workload(codec, Nat.sub(built, start), sample(12n, base))

def handle_base(start: Nat, base: Maybe<&2, Wide.Codec<Fixture.full_key()>>, family: Bool) -> IO(Unit):
  match base family:
    case None{} _: IO.die(Unit, 1, "Benchmark could not build the structural plan")
    case Some{+codec} False{}: after_prepare(codec, start, Some{Filter.Structural{codec}})
    case Some{+codec} True{}: after_prepare(codec, start, Filter.prepare_family(Fixture.full_key(), Some{codec}))

def measure(family: Bool) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    handle_base(start, Wide.compile(Fixture.full_key()), family)

def run(args: List<String>) -> IO(Unit):
  match args:
    case Con{exe, Con{"structural", rest}}: measure(False{})
    case Con{exe, Con{"family", rest}}: measure(True{})
    case _: IO.die(Unit, 1, "Use structural or family")

def main() -> IO(Unit):
  IO.bind(List<String>, Unit, IO.args(), args => run(args))
