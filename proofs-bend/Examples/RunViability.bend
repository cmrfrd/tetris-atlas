import Base
import ../Tetris/ViabilitySearch.bend as S
import ../Tetris/ViabilityCertificate.bend as C
import ../Tetris/ViabilityPartition.bend as P

def snapshots(xs: +List<S.Snapshot>,+i: Nat) -> String:
  match xs:
    case Nil{}: ""
    case Con{S.Snapshot{n,one,root,changes},tail}:
      Nat.show(i) ++ " boards=" ++ U32.show(n) ++ " singles=" ++ U32.show(one) ++
        " root=" ++ U32.show(root) ++ " changed=" ++ U32.show(changes) ++ "\n" ++ snapshots(tail,1n+i)

# One line per nonempty selected class or board. In class mode the
# columns are ID and membership bits. A ranking stores ID and rank.
type Output is Data:
  Summary{}
  Classes{}
  Boards{}

def row(+i: Nat,+bits: U32,used: Bool,rest: String) -> String:
  match used:
    case True{}: Nat.show(i) ++ " " ++ U32.show(bits) ++ "\n" ++ rest
    case False{}: rest

def render(n: Nat,table: Array<U32>,+classes: Bool,acc: String) -> String:
  match n:
    case 0n: acc
    case 1n++i:
      S.read(~U32,~U32,String,Array.get(U32,table,U32.from_nat(i)),rest => +entry =>
        +value = Bool.pick(U32,classes,P.flags(entry),entry)
        used = Bool.or(Bool.not(classes),U32.is_ne(P.population(entry),0))
        render(i,rest,classes,row(i,value,Bool.and(used,U32.is_ne(value,0)),acc)))

def emit(ok: Bool,message: String) -> IO(Unit):
  match ok:
    case True{}: IO.print(message)
    case False{}: IO.die(Unit,1,"FAILED independent closure check. " ++ message)

def checked(note: String,+region: C.Region,expected: S.Snapshot,audit: C.Audit) -> IO(Unit):
  S.Snapshot{n,one,root,changes} = expected
  C.Audit{+actual,+single,+errors} = audit
  ok = Bool.and(U32.is_zero(errors),Bool.and(U32.is_eq(n,actual),Bool.and(U32.is_eq(one,single),
    U32.is_eq(root,C.value(region,0)))))
  emit(ok,note ++ " replayed=" ++ U32.show(actual) ++ " last_draws=" ++ U32.show(single) ++ " errors=" ++ U32.show(errors))

def summary(+game: P.Game,f: P.Feature,t: P.Timing,mode: P.Bound,cert: C.Certificate,trace: +List<S.Snapshot>) -> IO(Unit):
  match mode cert trace:
    case _ _ Nil{}: IO.exit(1)
    case P.Upper{} C.Certificate{rows,n,k,s} Con{last,tail}:
      IO.print("upper classes=" ++ U32.show(n) ++ " retained=" ++ U32.show(k) ++ " multi_board=" ++ U32.show(s))
    case P.Lower{} C.Certificate{rows,n,k,s} Con{last,tail}:
      +region: C.Region = C.Region{f,rows}
      checked("lower classes=" ++ U32.show(n) ++ " retained=" ++ U32.show(k) ++ " multi_board=" ++ U32.show(s),
        region,last,C.check(game,C.Closure{t},region))

def report(task: P.Task,output: Output,result: S.Outcome) -> IO(Unit):
  match task output result:
    case _ _ S.Outcome{False{},trace,members,classes}: IO.die(Unit,1,"UNKNOWN: iteration budget exhausted")
    case P.Task{+game,+f,t,mode} Summary{} S.Outcome{True{},+trace,members,classes}:
      do IO<Unit>:
        IO.write(snapshots(List.reverse(&2,S.Snapshot,trace),1n))
        summary(game,f,t,mode,C.extract(game,f,classes),trace)
    case P.Task{game,f,t,mode} Classes{} S.Outcome{True{},trace,members,classes}:
      IO.write(render(Nat.pow(2n,P.class_depth(game,f)),classes,True{},""))
    case P.Task{game,f,t,mode} Boards{} S.Outcome{True{},trace,members,classes}:
      IO.write(render(P.slots(game),members,False{},""))

def emit_ranks(n: Nat,result: S.Ranking) -> IO(Unit):
  match result:
    case S.Unresolved{}: IO.die(Unit,1,"UNKNOWN: the upper classes have not all been eliminated")
    case S.Excluded{ranks}: IO.write(render(n,ranks,False{},""))

def usage() -> IO(Unit):
  IO.die(Unit,2,"usage: viability oi|ot skyline|holes|1..7|cells1..cells7|concrete|paired|separation refill|draw lower|upper summary|classes|boards or GAME FEATURE ranks")

def launch(+task: P.Task,mode: String) -> IO(Unit):
  match mode:
    case "summary": report(task,Summary{},S.search(task,64n))
    case "classes": report(task,Classes{},S.search(task,64n))
    case "boards": report(task,Boards{},S.search(task,64n))
    case _: usage()

def run(+g: P.Game,+f: P.Feature,args: List<String>) -> IO(Unit):
  match args:
    case ["ranks"]: emit_ranks(Nat.pow(2n,P.class_depth(g,f)),S.rank(g,f,64n))
    case ["refill","lower",out]: launch(P.Task{g,f,P.Refill{},P.Lower{}},out)
    case ["refill","upper",out]: launch(P.Task{g,f,P.Refill{},P.Upper{}},out)
    case ["draw","lower",out]: launch(P.Task{g,f,P.EveryDraw{},P.Lower{}},out)
    case ["draw","upper",out]: launch(P.Task{g,f,P.EveryDraw{},P.Upper{}},out)
    case _: usage()

def parse(game: Maybe<&2,P.Game>,feature: Maybe<&2,P.Feature>,args: List<String>) -> IO(Unit):
  match game feature:
    case Some{g} Some{f}: run(g,f,args)
    case _ _: usage()

def cmd(args: List<String>) -> IO(Unit):
  match args:
    case Con{program,Con{+g,Con{f,rest}}}: parse(P.parse_game(g),P.parse_feature(f,String.eq(g,"oi")),rest)
    case _: usage()

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    cmd(args)
