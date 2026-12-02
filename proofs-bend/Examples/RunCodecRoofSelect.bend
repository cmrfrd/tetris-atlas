import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Rank
import ../Tetris/CodecRoofSelect.bend as Sparse
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as Fixture
import ./RunCodecRoofMemo.bend as Memo
import ./RunCodecRoofUpper.bend as Roof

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

def decode(mode: Mode,id: Digits.Number) -> Dense.Outcome<Word(80n)>:
  match mode:
    case Ordinary{plan}: Dense.decode_with(~Bound.exact_charged,80n,plan,id)
    case Direct{}: Sparse.decode(80n,Roof.key(),prefix(),1000000000n,id)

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

def controls(out: Dense.Outcome<Dense.Plan<80n>>) -> IO(Unit):
  match out:
    case Dense.Found{+plan}:
      +capacity = Dense.capacity(80n,plan)
      do IO<Unit>:
        Check.check("capacity_endpoint",Memo.outcome(Word(80n),Sparse.decode(80n,Roof.key(),prefix(),1000000000n,capacity)),"missing")
        Check.check("noncanonical",Memo.outcome(Word(80n),Sparse.decode(80n,Roof.key(),prefix(),0n,Digits.NumberDigit{0n,Digits.NumberZero{}})),"missing")
        Check.check("unsupported_prefix",Memo.outcome(Word(80n),Sparse.decode(80n,Roof.key(),[],0n,Digits.NumberZero{})),"unsupported")
        Check.check("cutoff",Memo.outcome(Word(80n),Sparse.decode(80n,Roof.key(),prefix(),0n,Digits.NumberZero{})),"deferred")
    case _: IO.die(Unit,1,"control plan unavailable")

def dispatch(args: List<String>,items: +List<Fixture.Probe<80n>>) -> IO(Unit):
  match args:
    case Con{_,Con{"controls",_}}: controls(Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n))
    case Con{_,Con{"ordinary",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        ordinary(start,Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n),items)
    case _:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,Direct{},items)

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),args => dispatch(args,probes([3,12,1048572])))
