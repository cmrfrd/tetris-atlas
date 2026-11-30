import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofDense.bend as Dense
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/CodecRowSweepWide.bend as Wide
import ./CodecReachability.bend as Bits
import ./RunCodecRoofCount.bend as Check
import ./RunCodecRoofUpper.bend as Fixture

def cursor(columns: Nat) -> Sweep.Cursor:
  Dense.restrict(200n,Sweep.Cursor{Residual.rules(Fixture.key()),Residual.initial(Fixture.key())},Fixture.front(columns,89983))

def show_rank(rank: Dense.Outcome<Digits.Number>) -> String:
  match rank:
    case Dense.Found{id}: Digits.show(id)
    case Dense.Missing{}: "missing"
    case Dense.Deferred{}: "deferred"
    case Dense.Unsupported{}: "unsupported"

def show_decode(word: Dense.Outcome<Word(20n)>) -> String:
  match word:
    case Dense.Found{_}: "found"
    case Dense.Missing{}: "missing"
    case Dense.Deferred{}: "deferred"
    case Dense.Unsupported{}: "unsupported"

def missing_count(rank: Dense.Outcome<Dense.Plan<20n>>) -> String:
  match rank:
    case Dense.Found{_}: "found"
    case Dense.Missing{}: "missing"
    case Dense.Deferred{}: "deferred"
    case Dense.Unsupported{}: "unsupported"

def fork_result(fork: Dense.Outcome<Dense.Fork>) -> String:
  match fork:
    case Dense.Unsupported{}: "unsupported"
    case Dense.Deferred{}: "deferred"
    case _: "wrong"

def use_board(+plan: Dense.Plan<20n>, +id: Digits.Number, decoded: Dense.Outcome<Word(20n)>) -> IO(Unit):
  match decoded:
    case Dense.Found{board}: Check.check("dense_round_trip",show_rank(Dense.encode(20n,plan,board)),Digits.show(id))
    case _: IO.die(Unit,1,"Dense codec failed to decode an admitted ID")

def check_plan(plan: Dense.Outcome<Dense.Plan<20n>>) -> IO(Unit):
  match plan:
    case Dense.Found{+ready}:
      +size = Dense.capacity(20n,ready)
      +last = Digits.subtract(size,Digits.single(1n),0n)
      +zero : Digits.Number = Digits.NumberZero{}
      do IO<Unit>:
        Check.check("removed",Digits.show(Digits.subtract(Wide.mass(20n,cursor(9n)),size,0n)),"323602")
        Check.check("excluded_board",show_rank(Dense.encode(20n,ready,Bits.prepend_column(20n,0n,89983,WNil{}))),"missing")
        Check.check("last_word",show_rank(Dense.encode(20n,ready,Bits.prepend_column(20n,0n,1048575,WNil{}))),Digits.show(last))
        Check.check("invalid_rank",show_decode(Dense.decode(20n,ready,size)),"missing")
        Check.check("noncanonical_rank",show_decode(Dense.decode(20n,ready,Digits.NumberDigit{0n,zero})),"missing")
        use_board(ready,zero,Dense.decode(20n,ready,zero))
        use_board(ready,last,Dense.decode(20n,ready,last))
    case _: IO.die(Unit,1,"Dense codec test setup failed")

# These masks include retained boards below and above the excluded IDs.
def samples(masks: +List<U32>) -> +List<Word(20n)>:
  match masks:
    case Nil{}: []
    case Con{head,tail}: Con{Bits.prepend_column(20n,0n,head,WNil{}),samples(tail)}

def extend(boards: +List<Word(20n)>) -> +List<Word(40n)>:
  match boards:
    case Nil{}: []
    case Con{head,tail}: Con{Bits.prepend_column(20n,20n,392811,head),extend(tail)}

type Mode<-n: Nat> is Data:
  Roof{plan: Dense.Plan<n>}
  Structural{root: Sweep.Cursor}

def encode(n: Nat, mode: Mode<n>, board: Word(n)) -> Dense.Outcome<Digits.Number>:
  match mode:
    case Roof{plan}: Dense.encode(n,plan,board)
    case Structural{root}: Dense.lift(Digits.Number,Wide.rank(n,root,board))

def decode(+n: Nat, mode: Mode<n>, id: Digits.Number) -> Dense.Outcome<Word(n)>:
  match mode:
    case Roof{plan}: Dense.decode(n,plan,id)
    case Structural{root}: Dense.lift(Word(n),Wide.select(n,root,id))

type Probe<-n: Nat> is Data:
  Probe{board: Word(n), id: Digits.Number}

def save(-n: Nat, board: Word(n), rank: Dense.Outcome<Digits.Number>, rest: +List<Probe<n>>) -> +List<Probe<n>>:
  match rank:
    case Dense.Found{id}: Con{Probe{board,id},rest}
    case _: rest

def encode_all(+n: Nat, +mode: Mode<n>, boards: +List<Word(n)>) -> +List<Probe<n>>:
  match boards:
    case Nil{}: []
    case Con{+board,rest}: save(n,board,encode(n,mode,board),encode_all(n,mode,rest))

def matches(n: Nat, expected: Word(n), decoded: Dense.Outcome<Word(n)>) -> Nat:
  match decoded:
    case Dense.Found{board}: Bool.pick(Nat,Cmp.is_eq(Word.cmp(n,expected,board)),1n,0n)
    case _: 0n

def verify_all(+n: Nat, +mode: Mode<n>, probes: +List<Probe<n>>) -> Nat:
  match probes:
    case Nil{}: 0n
    case Con{Probe{board,id},rest}: Nat.add(matches(n,board,decode(n,mode,id)),verify_all(n,mode,rest))

def report(+start: Nat,+built: Nat,+encoded: Nat,+count: Nat) -> IO(Unit):
  do IO<Unit>:
    done : Nat <- IO.now()
    IO.print(String.concat(["verified=",Nat.show(count)," build_ms=",Nat.show(Nat.sub(built,start)),
      " encode_ms=",Nat.show(Nat.sub(encoded,built))," decode_ms=",Nat.show(Nat.sub(done,encoded))]))
    Check.check("sample_count",Nat.show(count),"6")

def measure(n: Nat, +start: Nat, +built: Nat, mode: Mode<n>, probes: +List<Probe<n>>) -> IO(Unit):
  do IO<Unit>:
    encoded : Nat <- IO.now()
    report(start,built,encoded,verify_all(n,mode,probes))

def bench(+n: Nat, +start: Nat, +mode: Mode<n>, boards: +List<Word(n)>) -> IO(Unit):
  do IO<Unit>:
    built : Nat <- IO.now()
    measure(n,start,built,mode,encode_all(n,mode,boards))

def bench_dense(n: Nat, start: Nat, plan: Dense.Outcome<Dense.Plan<n>>, boards: +List<Word(n)>) -> IO(Unit):
  match plan:
    case Dense.Found{ready}: bench(n,start,Roof{ready},boards)
    case _: IO.die(Unit,1,"Dense codec benchmark setup failed")

def bench_wide(n: Nat, start: Nat, root: Sweep.Cursor, size: Digits.Number, boards: +List<Word(n)>) -> IO(Unit):
  match size:
    case Digits.NumberZero{}: IO.die(Unit,1,"Structural codec benchmark setup failed")
    case _: bench(n,start,Structural{root},boards)

def run_bench(+n: Nat, columns: Nat, fuel: Nat, roof: Bool, boards: +List<Word(n)>) -> IO(Unit):
  match roof:
    case True{}:
      do IO<Unit>:
        start : Nat <- IO.now()
        bench_dense(n,start,Dense.focus(n,Fixture.key(),Fixture.front(columns,89983),fuel),boards)
    case False{}:
      do IO<Unit>:
        start : Nat <- IO.now()
        +root : Sweep.Cursor = cursor(columns)
        bench_wide(n,start,root,Wide.mass(n,root),boards)

def audit_word(keep: Bool, +plan: Dense.Plan<14n>, +word: Word(14n), +id: Digits.Number, rank: Dense.Outcome<Digits.Number>) -> Bool:
  match keep rank:
    case False{} Dense.Missing{}: True{}
    case True{} Dense.Found{actual}:
      Bool.and(Cmp.is_eq(Digits.cmp(actual,id)),Nat.is_eq(matches(14n,word,Dense.decode(14n,plan,id)),1n))
    case _ _: False{}

def audit(+plan: Dense.Plan<14n>, left: Nat, +last: Nat, +rank: Nat, +failed: Nat) -> IO(Unit):
  match left:
    case 0n:
      do IO<Unit>:
        Check.check("exhaustive_retained",Nat.show(rank),"2036")
        Check.check("exhaustive_capacity",Digits.show(Dense.capacity(14n,plan)),Nat.show(rank))
        Check.check("exhaustive_failures",Nat.show(failed),"0")
    case 1n+k:
      +mask = U32.from_nat(last)
      +board = Fixture.sample(mask)
      +keep = Bool.and(Catalog.accepts_stats(10n,85n,Catalog.measure(Cells.columns(board))),Bool.not(Roof.excluded(board)))
      +word = Bits.prepend_column(14n,0n,mask,WNil{})
      +ok = audit_word(keep,plan,word,Digits.single(rank),Dense.encode(14n,plan,word))
      audit(plan,k,1n+last,Nat.add(rank,Bool.pick(Nat,keep,1n,0n)),Nat.add(failed,Bool.pick(Nat,ok,0n,1n)))

# This prefix spans two distinct terminal roof decisions. Scan every last
# column in increasing order, using the physical filter and structural rule.
def audit_plan(plan: Dense.Outcome<Dense.Plan<14n>>) -> IO(Unit):
  match plan:
    case Dense.Found{ready}: audit(ready,16384n,114688n,0n,0n)
    case _: IO.die(Unit,1,"Exhaustive dense codec setup failed")

def dispatch(args: List<String>, +boards: +List<Word(20n)>) -> IO(Unit):
  match args:
    case Con{_,Con{"roof",Nil{}}}: run_bench(20n,9n,240n,True{},boards)
    case Con{_,Con{"structural",Nil{}}}: run_bench(20n,9n,240n,False{},boards)
    case Con{_,Con{"roof-eight",Nil{}}}: run_bench(40n,8n,57600n,True{},extend(boards))
    case Con{_,Con{"structural-eight",Nil{}}}: run_bench(40n,8n,57600n,False{},extend(boards))
    case Con{_,Con{"exhaustive",Nil{}}}:
      audit_plan(Dense.focus(14n,Fixture.key(),List.take(&2,Bool,Fixture.front(10n,114688),186n),240n))
    case _:
      do IO<Unit>:
        Check.check("root_deferred",missing_count(Dense.focus(20n,Fixture.key(),Fixture.front(9n,89983),0n)),"deferred")
        Check.check("bad_prefix_length",missing_count(Dense.focus(20n,Fixture.key(),[],240n)),"unsupported")
        Check.check("bad_partition",fork_result(Dense.split_at(Digits.radix(),
          Dense.Mass{Digits.single(10n),Digits.single(5n)},Digits.single(8n),Upper.Exact{Digits.single(2n)})),"unsupported")
        Check.check("deferred_branch",fork_result(Dense.split_at(Digits.radix(),
          Dense.Mass{Digits.single(10n),Digits.single(5n)},Digits.single(8n),Upper.Deferred{})),"deferred")
        check_plan(Dense.focus(20n,Fixture.key(),Fixture.front(9n,89983),240n))

def main() -> IO(Unit):
  IO.bind(List<String>,Unit,IO.args(),args => dispatch(args,samples([3,12,48,1048572,1048563,1048527])))
