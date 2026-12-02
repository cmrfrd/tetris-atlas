import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofMemo.bend as Memo
import ./CodecReachability.bend as Bits
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as Fixture
import ./RunCodecRoofUpper.bend as Roof

def must_take(-n: Nat,out: Dense.Outcome<Memo.Plan<n>>,run: @+plan: Memo.Plan<n> -> IO(Unit)) -> IO(Unit):
  match out:
    case Dense.Found{+plan}: run(plan)
    case _: IO.die(Unit,1,"roof cache warm failed")

def outcome(-A: Data,out: Dense.Outcome<A>) -> String:
  match out:
    case Dense.Found{_}: "found"
    case Dense.Missing{}: "missing"
    case Dense.Deferred{}: "deferred"
    case Dense.Unsupported{}: "unsupported"

def guard(capacity: Digits.Number,+cache: Memo.Plan<80n>) -> IO(Unit):
  do IO<Unit>:
    Check.check("capacity_end",outcome(Word(80n),Memo.decode(80n,cache,capacity)),"missing")
    Check.check("noncanonical",outcome(Word(80n),Memo.decode(80n,cache,Digits.NumberDigit{0n,Digits.NumberZero{}})),"missing")

def board(last: U32) -> Word(80n):
  Bits.prepend_column(20n,60n,313213,
    Bits.prepend_column(20n,40n,621688,
      Bits.prepend_column(20n,20n,392811,Bits.prepend_column(20n,0n,last,WNil{}))))

# The two hints share the first three suffix columns. The middle board
# takes an unhinted branch of the final column.
def prepare(mode: Bool,+cache: Memo.Plan<80n>,run: @+ready: Memo.Plan<80n> -> IO(Unit)) -> IO(Unit):
  match mode:
    case False{}: run(cache)
    case True{}:
      must_take(80n,Memo.warm(80n,0n,board(3),cache),+left =>
        must_take(80n,Memo.warm(80n,0n,board(1048572),left),run))

def encode_all(+cache: Memo.Plan<80n>,boards: +List<U32>) -> +List<Fixture.Probe<80n>>:
  match boards:
    case Nil{}: []
    case Con{mask,tail}:
      +word = board(mask)
      Fixture.save(80n,word,Memo.encode(80n,cache,word),encode_all(cache,tail))

def verify_all(+cache: Memo.Plan<80n>,probes: +List<Fixture.Probe<80n>>) -> Nat:
  match probes:
    case Nil{}: 0n
    case Con{Fixture.Probe{board,id},rest}:
      Nat.add(Fixture.matches(80n,board,Memo.decode(80n,cache,id)),verify_all(cache,rest))

def ids(probes: +List<Fixture.Probe<80n>>) -> +List<String>:
  match probes:
    case Nil{}: []
    case Con{Fixture.Probe{_,id},tail}: Con{Digits.show(id),Con{",",ids(tail)}}

def finish(capacity: Digits.Number,+cache: Memo.Plan<80n>,+start: Nat,+built: Nat,+warmed: Nat,
  +probes: +List<Fixture.Probe<80n>>) -> IO(Unit):
  do IO<Unit>:
    +encoded : Nat <- IO.now()
    count : Nat <- IO.pure(Nat,verify_all(cache,probes))
    done : Nat <- IO.now()
    Check.check("round_trips",Nat.show(count),"3")
    guard(capacity,cache)
    IO.print(String.concat(["ids=",String.concat(ids(probes))]))
    IO.print(String.concat(["build_ms=",Nat.show(Nat.sub(built,start)),
      " warm_ms=",Nat.show(Nat.sub(warmed,built))," encode_ms=",Nat.show(Nat.sub(encoded,warmed)),
      " decode_ms=",Nat.show(Nat.sub(done,encoded))]))

def trial(mode: Bool,+start: Nat,opened: Dense.Outcome<Dense.Plan<80n>>) -> IO(Unit):
  match opened:
    case Dense.Found{+dense}:
      capacity = Dense.capacity(80n,dense)
      do IO<Unit>:
        built : Nat <- IO.now()
        prepare(mode,Memo.open(80n,dense),+cache =>
          do IO<Unit>:
            warmed : Nat <- IO.now()
            finish(capacity,cache,start,built,warmed,encode_all(cache,[3,12,1048572])))
    case _: IO.die(Unit,1,"roof cache setup failed")

def run(mode: Bool) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    trial(mode,start,Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),Roof.front(6n,89983),1000000000n))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_,Con{"warm",_}}: run(True{})
    case _: run(False{})

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),dispatch)
