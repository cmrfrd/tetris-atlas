import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSelect.bend as Sparse
import ../Tetris/CodecRoofSpectrumSelect.bend as Cached
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as Fixture
import ./RunCodecRoofMemo.bend as Memo
import ./RunCodecRoofUpper.bend as Roof
import ./RunCodecRoofRank.bend as RankFixture

def prefix() -> +List<Bool>:
  Roof.front(6n,89983)

def probes(masks: +List<U32>) -> +List<Fixture.Probe<80n>>:
  match masks:
    case Nil{}: []
    case Con{mask,tail}:
      +board = Memo.board(mask)
      Fixture.save(80n,board,Rank.encode(80n,Roof.key(),prefix(),1000000000n,board),probes(tail))

type Mode is Data:
  Ordinary{plan: Dense.Plan<80n>}
  Direct{}
  Spectrum{}

def decode(mode: Mode,id: Digits.Number) -> Dense.Outcome<Word(80n)>:
  match mode:
    case Ordinary{plan}: Dense.decode_with(~Bound.exact_charged,80n,plan,id)
    case Direct{}: Sparse.decode(80n,Roof.key(),prefix(),1000000000n,id)
    case Spectrum{}: Cached.decode(80n,Roof.key(),prefix(),1000000000n,id)

def count(+mode: Mode,items: +List<Fixture.Probe<80n>>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{Fixture.Probe{board,id},tail}:
      Nat.add(Fixture.matches(80n,board,decode(mode,id)),count(mode,tail))

def report(+start: Nat,+ready: Nat,round_trips: Nat) -> IO(Unit):
  do IO<Unit>:
    stop : Nat <- IO.now()
    Check.check("decoded",Nat.show(round_trips),"3")
    IO.print(String.concat(["setup_ms=",Nat.show(Nat.sub(ready,start))," decode_ms=",Nat.show(Nat.sub(stop,ready))]))

def trial(+start: Nat,mode: Mode,items: +List<Fixture.Probe<80n>>) -> IO(Unit):
  do IO<Unit>:
    ready : Nat <- IO.now()
    report(start,ready,count(mode,items))

def ordinary(start: Nat,out: Dense.Outcome<Dense.Plan<80n>>,items: +List<Fixture.Probe<80n>>) -> IO(Unit):
  match out:
    case Dense.Found{plan}: trial(start,Ordinary{plan},items)
    case _: IO.die(Unit,1,"ordinary plan unavailable")

def read(cached: Bool,+n: Nat,bits: +List<Bool>,fuel: Nat,id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match cached:
    case False{}: Sparse.decode(n,Roof.key(),bits,fuel,id)
    case True{}: Cached.decode(n,Roof.key(),bits,fuel,id)

def controls(+cached: Bool,out: Dense.Outcome<Dense.Plan<80n>>) -> IO(Unit):
  match out:
    case Dense.Found{+plan}:
      +capacity = Dense.capacity(80n,plan)
      do IO<Unit>:
        Check.check("capacity_endpoint",Memo.outcome(Word(80n),read(cached,80n,prefix(),1000000000n,capacity)),"missing")
        Check.check("noncanonical",Memo.outcome(Word(80n),read(cached,80n,prefix(),0n,Digits.NumberDigit{0n,Digits.NumberZero{}})),"missing")
        Check.check("unsupported_prefix",Memo.outcome(Word(80n),read(cached,80n,[],0n,Digits.NumberZero{})),"unsupported")
        Check.check("cutoff",Memo.outcome(Word(80n),read(cached,80n,prefix(),0n,Digits.NumberZero{})),"deferred")
    case _: IO.die(Unit,1,"control plan unavailable")

# Base-2^37 digits from the rank benchmark in little-endian order.
def stored_id(parts: +List<+Sigma<Nat,_ => Nat>>) -> Digits.Number:
  match parts:
    case Nil{}: Digits.NumberZero{}
    case Con{(low,high),rest}:
      Digits.NumberDigit{Nat.add(low,Nat.mul(16777216n,high)),stored_id(rest)}

def fixed_probes() -> +List<Fixture.Probe<80n>>:
  [Fixture.Probe{Memo.board(3),stored_id([(15745569n,7531n),(10951775n,4866n),(1n,0n)])},
    Fixture.Probe{Memo.board(12),stored_id([(15745574n,7531n),(10951775n,4866n),(1n,0n)])},
    Fixture.Probe{Memo.board(1048572),stored_id([(15829320n,7531n),(10951775n,4866n),(1n,0n)])}]

def four(cached: Bool) -> IO(Unit):
  +id = stored_id([(7405883n,4716n),(8921131n,6478n),(5714414n,2855n),(60n,0n)])
  do IO<Unit>:
    start : Nat <- IO.now()
    found : Nat <- IO.pure(Nat,Fixture.matches(120n,RankFixture.four_columns(3),
      read(cached,120n,Roof.front(4n,89983),1000000000n,id)))
    stop : Nat <- IO.now()
    Check.check("decoded",Nat.show(found),"1")
    IO.print(String.concat(["decode_ms=",Nat.show(Nat.sub(stop,start))]))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_,Con{"controls",_}}: controls(False{},Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n))
    case Con{_,Con{"cached-controls",_}}: controls(True{},Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n))
    case Con{_,Con{"four-sparse",_}}: four(False{})
    case Con{_,Con{"four-cached",_}}: four(True{})
    case Con{_,Con{"fixed-sparse",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,Direct{},fixed_probes())
    case Con{_,Con{"fixed-cached",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,Spectrum{},fixed_probes())
    case Con{_,Con{"cached",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,Spectrum{},probes([3,12,1048572]))
    case Con{_,Con{"ordinary",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        ordinary(start,Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n),probes([3,12,1048572]))
    case _:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,Direct{},probes([3,12,1048572]))

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),dispatch)
