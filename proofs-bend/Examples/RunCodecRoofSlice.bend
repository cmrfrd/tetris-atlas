import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofDense.bend as Dense
import ./RunCodecRoofDense.bend as Fixture
import ./RunCodecRoofUpper.bend as RoofFixture
import ./CodecReachability.bend as Bits
import ../Tetris/CodecRoofSlice.bend as Slice
import ../Tetris/CodecPrefix.bend as Prefix
import ./RunCodecRoofCount.bend as Check

type Mode<-p: Nat, -n: Nat> is Data:
  Full{plan: Dense.Plan<Nat.add(p,n)>}
  Warm{slice: Slice.Slice<n>}

def encoding(+p: Nat,+n: Nat,mode: Mode<p,n>,prefix: Word(p),word: Word(n)) -> Dense.Outcome<Digits.Number>:
  match mode:
    case Full{plan}: Dense.encode(Nat.add(p,n),plan,Prefix.join(p,n,prefix,word))
    case Warm{slice}: Slice.encode(n,slice,word)

def decoded(+p: Nat,+n: Nat,mode: Mode<p,n>,+prefix: Word(p),+expected: Word(n),id: Digits.Number) -> Nat:
  match mode:
    case Full{plan}: Fixture.matches(Nat.add(p,n),Prefix.join(p,n,prefix,expected),Dense.decode(Nat.add(p,n),plan,id))
    case Warm{slice}: Fixture.matches(n,expected,Slice.decode(n,slice,id))

def encoded(+p: Nat,+n: Nat,+mode: Mode<p,n>,+prefix: Word(p),boards: +List<Word(n)>) -> +List<Fixture.Probe<n>>:
  match boards:
    case Nil{}: []
    case Con{+head,tail}: Fixture.save(n,head,encoding(p,n,mode,prefix,head),encoded(p,n,mode,prefix,tail))

def checked(+p: Nat,+n: Nat,+mode: Mode<p,n>,+prefix: Word(p),probes: +List<Fixture.Probe<n>>) -> Nat:
  match probes:
    case Nil{}: 0n
    case Con{Fixture.Probe{word,id},tail}: Nat.add(decoded(p,n,mode,prefix,word,id),checked(p,n,mode,prefix,tail))

def ids(-n: Nat,probes: +List<Fixture.Probe<n>>) -> +List<String>:
  match probes:
    case Nil{}: []
    case Con{Fixture.Probe{_,id},tail}: Con{Digits.show(id),ids(n,tail)}

def finish(+p: Nat,+n: Nat,mode: Mode<p,n>,prefix: Word(p),+probes: +List<Fixture.Probe<n>>,+start: Nat,+built: Nat) -> IO(Unit):
  do IO<Unit>:
    encoded_at : Nat <- IO.now()
    Fixture.report(start,built,encoded_at,checked(p,n,mode,prefix,probes))
    IO.print(String.concat(["ids=",String.join(ids(n,probes),",")]))

def run_mode(+p: Nat,+n: Nat,+mode: Mode<p,n>,+prefix: Word(p),+boards: +List<Word(n)>,+start: Nat) -> IO(Unit):
  do IO<Unit>:
    built : Nat <- IO.now()
    finish(p,n,mode,prefix,encoded(p,n,mode,prefix,boards),start,built)

def rejects(-n: Nat,result: Dense.Outcome<Word(n)>) -> String:
  match result:
    case Dense.Missing{}: "missing"
    case _: "wrong"

def bounds(+n: Nat,+slice: Slice.Slice<n>) -> IO(Unit):
  Slice.Slice{plan,+first} = slice
  do IO<Unit>:
    Check.check("slice_below",rejects(n,Slice.decode(n,slice,Digits.subtract(first,Digits.single(1n),0n))),"missing")
    Check.check("slice_end",rejects(n,Slice.decode(n,slice,Digits.add(first,Dense.capacity(n,plan)))),"missing")
    Check.check("slice_noncanonical",rejects(n,Slice.decode(n,slice,Digits.NumberDigit{0n,Digits.NumberZero{}})),"missing")

def ready(+p: Nat,+n: Nat,+prefix: Word(p),+boards: +List<Word(n)>,+start: Nat,
  result: Dense.Outcome<Slice.Slice<n>>) -> IO(Unit):
  match result:
    case Dense.Found{+slice}:
      do IO<Unit>:
        run_mode(p,n,Warm{slice},prefix,boards,start)
        bounds(n,slice)
    case _: IO.die(Unit,1,"warm failed")

def setup(+p: Nat,+n: Nat,warm: Bool,+prefix: Word(p),+boards: +List<Word(n)>,+start: Nat,result: Dense.Outcome<Dense.Plan<Nat.add(p,n)>>) -> IO(Unit):
  match warm result:
    case True{} Dense.Found{plan}: ready(p,n,prefix,boards,start,Slice.prepare(p,n,prefix,plan))
    case False{} Dense.Found{plan}: run_mode(p,n,Full{plan},prefix,boards,start)
    case _ _: IO.die(Unit,1,"focus failed")

def run(+p: Nat,+n: Nat,columns: Nat,warm: Bool,prefix: Word(p),boards: +List<Word(n)>) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    setup(p,n,warm,prefix,boards,start,Dense.focus(Nat.add(p,n),RoofFixture.key(),RoofFixture.front(columns,89983),100000000n))

def dispatch(args: List<String>,+boards: +List<Word(20n)>) -> IO(Unit):
  match args:
    case Con{_,Con{"seven",Nil{}}}: run(40n,20n,7n,False{},Bits.prepend_column(20n,20n,621688,Bits.prepend_column(20n,0n,392811,WNil{})),boards)
    case Con{_,Con{"seven-warm",Nil{}}}: run(40n,20n,7n,True{},Bits.prepend_column(20n,20n,621688,Bits.prepend_column(20n,0n,392811,WNil{})),boards)
    case Con{_,Con{"eight-warm",Nil{}}}: run(20n,20n,8n,True{},Bits.prepend_column(20n,0n,392811,WNil{}),boards)
    case _: run(20n,20n,8n,False{},Bits.prepend_column(20n,0n,392811,WNil{}),boards)

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),args => dispatch(args,Fixture.samples([3,12,48,1048572,1048563,1048527])))
