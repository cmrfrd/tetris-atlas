import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofRank.bend as Sparse
import ../Tetris/CodecRoofSpectrumRank.bend as Cached
import ./CodecReachability.bend as Bits
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofDense.bend as Fixture
import ./RunCodecRoofMemo.bend as Memo
import ./RunCodecRoofUpper.bend as Roof

type Mode is Data:
  Ordinary{plan: Dense.Plan<80n>}
  SparseRank{}
  CachedRank{}

def prefix() -> +List<Bool>:
  Roof.front(6n,89983)

def rank(mode: Mode,word: Word(80n)) -> Dense.Outcome<Digits.Number>:
  match mode:
    case Ordinary{plan}: Dense.encode_with(~Bound.exact_charged,80n,plan,word)
    case SparseRank{}: Sparse.encode(80n,Roof.key(),prefix(),1000000000n,word)
    case CachedRank{}: Cached.encode(80n,Roof.key(),prefix(),1000000000n,word)

def save(outcome: Dense.Outcome<Digits.Number>,rest: +List<Digits.Number>) -> +List<Digits.Number>:
  match outcome:
    case Dense.Found{id}: Con{id,rest}
    case _: rest

def ranks(+mode: Mode,masks: +List<U32>) -> +List<Digits.Number>:
  match masks:
    case Nil{}: []
    case Con{mask,tail}: save(rank(mode,Memo.board(mask)),ranks(mode,tail))

def decimal(ids: +List<Digits.Number>) -> +List<String>:
  match ids:
    case Nil{}: []
    case Con{id,rest}: Con{Digits.show(id),Con{",",decimal(rest)}}

def report(+start: Nat,+ready: Nat,+ids: +List<Digits.Number>) -> IO(Unit):
  do IO<Unit>:
    stop : Nat <- IO.now()
    Check.check("encodings",Nat.show(List.length(&2,Digits.Number,ids)),"3")
    IO.print(String.concat(["ids=",String.concat(decimal(ids))]))
    IO.print(String.concat(["setup_ms=",Nat.show(Nat.sub(ready,start))," encode_ms=",Nat.show(Nat.sub(stop,ready))]))

def trial(+start: Nat,mode: Mode) -> IO(Unit):
  do IO<Unit>:
    ready : Nat <- IO.now()
    report(start,ready,ranks(mode,[3,12,1048572]))

def ordinary(start: Nat,result: Dense.Outcome<Dense.Plan<80n>>) -> IO(Unit):
  match result:
    case Dense.Found{plan}: trial(start,Ordinary{plan})
    case _: IO.die(Unit,1,"dense setup failed")

def controls(~encode: @n: Nat -> Catalog.Key -> +List<Bool> -> Nat -> Word(n) -> Dense.Outcome<Digits.Number>) -> IO(Unit):
  do IO<Unit>:
    Check.check("empty",Fixture.show_rank(encode(200n,Roof.key(),[],0n,Word.zero(200n))),"0")
    Check.check("bad_prefix_length",Fixture.show_rank(encode(20n,Roof.key(),[],0n,Word.zero(20n))),"unsupported")
    Check.check("rejected_board",Fixture.show_rank(encode(20n,Roof.key(),Roof.front(9n,89983),1000000000n,
      Bits.prepend_column(20n,0n,89983,WNil{}))),"missing")
    Check.check("cutoff",Fixture.show_rank(encode(80n,Roof.key(),prefix(),0n,Memo.board(3))),"deferred")

def four_columns(last: U32) -> Word(120n):
  Bits.prepend_column(20n,100n,547125,Bits.prepend_column(20n,80n,275546,Memo.board(last)))

def focused(cached: Bool,+n: Nat,prefix: +List<Bool>,word: Word(n)) -> Dense.Outcome<Digits.Number>:
  match cached:
    case True{}: Cached.encode(n,Roof.key(),prefix,1000000000n,word)
    case False{}: Sparse.encode(n,Roof.key(),prefix,1000000000n,word)

def single(+start: Nat,out: Dense.Outcome<Digits.Number>) -> IO(Unit):
  match out:
    case Dense.Found{id}:
      do IO<Unit>:
        stop : Nat <- IO.now()
        IO.print(String.concat(["id=",Digits.show(id)," encode_ms=",Nat.show(Nat.sub(stop,start))]))
    case _: IO.die(Unit,1,Fixture.show_rank(out))

def four(cached: Bool) -> IO(Unit):
  do IO<Unit>:
    start : Nat <- IO.now()
    single(start,focused(cached,120n,Roof.front(4n,89983),four_columns(3)))

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case Con{_,Con{"controls",_}}: controls(~Sparse.encode)
    case Con{_,Con{"cached-controls",_}}: controls(~Cached.encode)
    case Con{_,Con{"cached",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,CachedRank{})
    case Con{_,Con{"four-cached",_}}: four(True{})
    case Con{_,Con{"four-sparse",_}}: four(False{})
    case Con{_,Con{"ordinary",_}}:
      do IO<Unit>:
        start : Nat <- IO.now()
        ordinary(start,Dense.focus_with(~Bound.exact_charged,80n,Roof.key(),prefix(),1000000000n))
    case _:
      do IO<Unit>:
        start : Nat <- IO.now()
        trial(start,SparseRank{})

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),dispatch)
