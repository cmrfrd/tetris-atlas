# Check a sparse class table without importing the search. Input is a
# strictly increasing list of decimal "class value" pairs. Zero is implicit.
import Base
import ../Tetris/FamilySearch.bend as Set
import ../Tetris/ViabilityPartition.bend as P
import ../Tetris/ViabilityCertificate.bend as C

def verdict(ok: Bool,message: String) -> IO(Unit):
  match ok:
    case False{}: IO.die(Unit,1,"rejected " ++ message)
    case True{}: IO.print("verified " ++ message)

def finish(rule: C.Condition,+root: U32,+n: U32,errors: U32,note: String) -> IO(Unit):
  match rule:
    case C.Closure{t}:
      verdict(Bool.and(C.has(root,P.refill()),U32.is_zero(errors)),"closure from empty" ++ note)
    case C.Exclusion{}:
      verdict(Bool.and(U32.is_ne(n,0),U32.is_zero(errors)),"exclusion root_rank=" ++ U32.show(root) ++ note)

def report(rule: C.Condition,+root: U32,audit: C.Audit) -> IO(Unit):
  C.Audit{+n,singles,+errors} = audit
  note = " boards=" ++ U32.show(n) ++ " last_draws=" ++ U32.show(singles) ++ " errors=" ++ U32.show(errors)
  finish(rule,root,n,errors,note)

def limit(rule: C.Condition) -> U32:
  match rule:
    case C.Exclusion{}: U32.not(0)
    case C.Closure{t}: P.mask(t)

type Input is Data:
  Input{min: U32,size: U32,limit: U32,rows: Set.BSet}

def checked(+id: U32,v: U32,size: U32,max: U32,rows: Set.BSet,ok: Bool) -> IO(Input):
  match ok:
    case False{}: IO.die(Input,2,"duplicate, unordered or out-of-range class/value")
    case True{}: IO.pure(Input,Input{U32.inc(id),size,max,Set.insert(rows,Set.Pack{id,0,0,0,0},v)})

def add(id: Maybe<&2,U32>,v: Maybe<&2,U32>,state: Input) -> IO(Input):
  match id v state:
    case Some{+i} Some{+value} Input{min,+size,+max,rows}:
      checked(i,value,size,max,rows,Bool.and(Bool.and(U32.is_ge(i,min),U32.is_lt(i,size)),
        Bool.and(U32.is_ne(value,0),U32.is_le(value,max))))
    case _ _ _: IO.die(Input,2,"expected two unsigned integers")

def parse(fields: +List<String>,state: Input) -> IO(Input):
  match fields:
    case [i,value]: add(U32.read(i),U32.read(value),state)
    case _: IO.die(Input,2,"expected a class and its value")

def consume(file: File,line: String,state: Input,eof: Bool,more: File -> Input -> IO(Set.BSet)) -> IO(Set.BSet):
  match state eof:
    case Input{min,size,max,rows} True{}:
      do IO<Set.BSet>:
        Unit <- File.close(file)
        return rows
    case old False{}:
      do IO<Set.BSet>:
        next : Input <- parse(String.split(String.trim(line),' '),old)
        more(file,next)

# Two unsigned decimal U32 fields need at most 21 characters before
# the newline. Reject a full buffer so a long row cannot become two.
def complete(file: File,+line: String,state: Input,more: File -> Input -> IO(Set.BSet),ok: Bool) -> IO(Set.BSet):
  match ok:
    case False{}: IO.die(Set.BSet,2,"class row too long")
    case True{}: consume(file,line,state,String.is_empty(line),more)

def line_read(result: File & Result<&1,&1,U32 & String,String>,state: Input,
  more: File -> Input -> IO(Set.BSet)) -> IO(Set.BSet):
  (file,contents) = result
  do IO<Set.BSet>:
    +line : String <- IO.pass(String,contents)
    complete(file,line,state,more,Nat.is_lt(String.length(line),64n))

def read(fuel: Nat,file: File,state: Input) -> IO(Set.BSet):
  match fuel:
    case 0n: IO.die(Set.BSet,2,"class table too long")
    case 1n+k:
      do IO<Set.BSet>:
        data : File & Result<&1,&1,U32 & String,String> <- File.read_line(file,64)
        line_read(data,state,handle => next => read(k,handle,next))

def run(+g: P.Game,+f: P.Feature,+rule: C.Condition,path: String) -> IO(Unit):
  +size = Nat.pow(2n,P.class_depth(g,f))
  do IO<Unit>:
    file : File <- IO.try(File,File.open(path,"r"))
    +rows : Set.BSet <- read(1n+size,file,Input{0,U32.from_nat(size),limit(rule),Set.Tip{}})
    report(rule,C.value(C.Region{f,rows},0),C.check(g,rule,C.Region{f,rows}))

def usage() -> IO(Unit):
  IO.die(Unit,2,"usage: check-viability GAME FEATURE refill|draw|ranks FILE")

def choose(g: Maybe<&2,P.Game>,f: Maybe<&2,P.Feature>,mode: String,path: String) -> IO(Unit):
  match g f mode:
    case Some{game} Some{part} "refill": run(game,part,C.Closure{P.Refill{}},path)
    case Some{game} Some{part} "draw": run(game,part,C.Closure{P.EveryDraw{}},path)
    case Some{game} Some{part} "ranks": run(game,part,C.Exclusion{},path)
    case _ _ _: usage()

def cmd(args: List<String>) -> IO(Unit):
  match args:
    case [program,+g,f,mode,path]: choose(P.parse_game(g),P.parse_feature(f,String.eq(g,"oi")),mode,path)
    case _: usage()

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    cmd(args)
