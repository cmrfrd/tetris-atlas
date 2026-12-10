import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as Cells
import ../Tetris/Policy.bend as P
import ../Tetris/Predecessor.bend as C
import ../Tetris/State.bend as R
import ../Tetris/Safety.bend as S
import ../Training/BoardEnvelope.bend as E
import ../Training/Metrics.bend as M

def Ranks() -> Data:
  Map<&2,U32>

def number(bits: U32) -> String:
  Nat.show(U32.to_nat(bits))

def words(values: +List<U32>) -> +List<String>:
  match values:
    case Nil{}: []
    case Con{bits,rest}: Con{number(bits),words(rest)}

def key(state: G.State) -> String:
  G.State{board,+mask} = state
  String.join(Con{number(G.refill(mask,U32.is_zero(mask))),words(Cells.columns(board))},",")

def lower(rank: U32, lookup: Ranks() & U32) -> Ranks() & Bool:
  (table,+child) = lookup
  (table,Bool.and(U32.is_ne(child,0),U32.is_lt(child,rank)))

def rejects_child(rank: U32, outcome: G.Outcome, table: Ranks()) -> Ranks() & Bool:
  match outcome:
    case G.Played{state,lines}: lower(rank,Map.get(U32,0,table,key(state)))
    case _: (table,True{})

def continuation(result: Ranks() & Bool, more: Ranks() -> Ranks() & Bool) -> Ranks() & Bool:
  match result:
    case (table,False{}): (table,False{})
    case (table,True{}): more(table)

def all_replies(+height: Nat, +rank: U32, +turn: G.Turn, moves: +List<P.AtlasMove>, table: Ranks()) -> Ranks() & Bool:
  match moves:
    case Nil{}: (table,True{})
    case Con{move, rest}:
      continuation(rejects_child(rank,E.play(E.Bounded{height,2n},turn,move),table),
        cache => all_replies(height,rank,turn,rest,cache))

def append_if(name: String, rank: U32, result: Ranks() & Bool) -> Ranks() & Bool:
  match result:
    case (table,False{}): (table,False{})
    case (table,True{}): (Map.set(&2,U32,table,name,rank),True{})

def admitted(height: Nat, +state: G.State) -> Bool:
  Bool.and(P.node_valid(state),E.accepts(E.Bounded{height,2n},M.surface(R.state_board(state))))

def new_row(height: Nat, +rank: U32, name: String, drawn: Maybe<&2,G.Turn>, table: Ranks(), old: U32) -> Ranks() & Bool:
  match drawn old:
    case Some{+turn} 0:
      append_if(name,rank,all_replies(height,rank,turn,C.actions(S.current(turn)),table))
    case _ _: (table,False{})

def fresh_row(height: Nat, rank: U32, name: String, drawn: Maybe<&2,G.Turn>, lookup: Ranks() & U32) -> Ranks() & Bool:
  (table,old) = lookup
  new_row(height,rank,name,drawn,table,old)

def check_row(height: Nat, +state: G.State, +rank: U32, piece: G.Piece, table: Ranks(), valid: Bool) -> Ranks() & Bool:
  match valid:
    case False{}: (table,False{})
    case True{}:
      +name = key(state)
      fresh_row(height,rank,name,G.draw(state,piece),Map.get(U32,0,table,name))

def prepend(first: Maybe<&2,U32>, rest: Maybe<&2,+List<U32>>) -> Maybe<&2,+List<U32>>:
  match first rest:
    case Some{value} Some{others}: Some{Con{value,others}}
    case _ _: None{}

def parse(fields: +List<String>) -> Maybe<&2,+List<U32>>:
  match fields:
    case Nil{}: Some{[]}
    case Con{head,rest}: prepend(U32.read(head),parse(rest))

def piece(id: U32) -> Maybe<&2,G.Piece>:
  match id:
    case 0: Some{G.O{}}
    case 1: Some{G.I{}}
    case 2: Some{G.S{}}
    case 3: Some{G.Z{}}
    case 4: Some{G.T{}}
    case 5: Some{G.L{}}
    case 6: Some{G.J{}}
    case _: None{}

def with_piece(+height: Nat, +state: G.State, +rank: U32, selected: Maybe<&2,G.Piece>, table: Ranks()) -> Ranks() & Bool:
  match selected:
    case None{}: (table,False{})
    case Some{draw}: check_row(height,state,rank,draw,table,Bool.and(admitted(height,state),U32.is_ne(rank,0)))

def row(height: Nat, fields: Maybe<&2,+List<U32>>, table: Ranks()) -> Ranks() & Bool:
  match fields:
    case Some{[mask,rank,id,a,b,c,d,e,f,g,h,i,j]}:
      with_piece(height,G.State{G.Board{a,b,c,d,e,f,g,h,i,j},mask},rank,piece(id),table)
    case _: (table,False{})

def report(count: Nat, rank: U32, proven: Bool) -> IO(Unit):
  match proven:
    case False{}: IO.die(Unit,1,"missing witness within the claimed horizon")
    case True{}: IO.print(String.join(["Bend verified rank",number(rank),"across",Nat.show(count),"states"]," "))

def complete(file: File, depth: U32, count: Nat, lookup: Ranks() & U32) -> IO(Unit):
  (unused,+rank) = lookup
  do IO<Unit>:
    Unit <- File.close(file)
    report(count,rank,Bool.and(U32.is_ne(rank,0),U32.is_le(rank,depth)))

def advance(file: File, count: Nat, checked: Ranks() & Bool, next: File -> Ranks() -> IO(Unit)) -> IO(Unit):
  match checked:
    case (table,True{}): next(file,table)
    case (table,False{}): IO.die(Unit,1,String.join(["invalid ranked row",Nat.show(1n+count)]," "))

def verify_line(file: File, height: Nat, depth: U32, count: Nat, table: Ranks(), +line: String, eof: Bool,
  next: File -> Ranks() -> IO(Unit)) -> IO(Unit):
  match eof:
    case True{}: complete(file,depth,count,Map.get(U32,0,table,key(G.init())))
    case False{}: advance(file,count,row(height,parse(String.split(String.trim(line),' ')),table),next)

def read_line(result: File & Result<&1,&1,U32 & String,String>, height: Nat, depth: U32, count: Nat, table: Ranks(),
  next: File -> Ranks() -> IO(Unit)) -> IO(Unit):
  (handle,contents) = result
  do IO<Unit>:
    +line : String <- IO.pass(String,contents)
    verify_line(handle,height,depth,count,table,line,String.is_empty(line),next)

def read(fuel: Nat, file: File, +height: Nat, +depth: U32, table: Ranks(), +count: Nat) -> IO(Unit):
  match fuel:
    case 0n: IO.die(Unit,2,"certificate exceeded the replay budget")
    case 1n+rest:
      do IO<Unit>:
        contents : File & Result<&1,&1,U32 & String,String> <- File.read_line(file,256)
        read_line(contents,height,depth,count,table,h => rows => read(rest,h,height,depth,rows,1n+count))

def begin(file: File, height: Nat, depth: U32, valid: Bool) -> IO(Unit):
  match valid:
    case True{}: read(2000000n,file,height,depth,Map.new(&2,U32),0n)
    case False{}: IO.die(Unit,2,"invalid height cap")

def bounds(file: File, rows: Maybe<&2,Nat>, horizon: Maybe<&2,U32>) -> IO(Unit):
  match rows horizon:
    case Some{+height} Some{depth}: begin(file,height,depth,Nat.is_le(height,20n))
    case _ _: IO.die(Unit,2,"invalid certificate bounds")

def header(file: File, fields: +List<String>) -> IO(Unit):
  match fields:
    case ["BAG-LOSS",h,d]: bounds(file,Nat.read(h),U32.read(d))
    case _: IO.die(Unit,2,"invalid certificate header")

def read_header(contents: File & Result<&1,&1,U32 & String,String>) -> IO(Unit):
  (handle,result) = contents
  do IO<Unit>:
    line : String <- IO.pass(String,result)
    header(handle,String.split(String.trim(line),' '))

def run(path: String) -> IO(Unit):
  do IO<Unit>:
    file : File <- IO.try(File,File.open(path,"r"))
    contents : File & Result<&1,&1,U32 & String,String> <- File.read_line(file,256)
    read_header(contents)

def dispatch(args: List<String>) -> IO(Unit):
  match args:
    case [exe,path]: run(path)
    case _: IO.die(Unit,2,"usage: check-boundary-loss CERTIFICATE")

def main() -> IO(Unit):
  do IO<Unit>:
    args : List<String> <- IO.args()
    dispatch(args)
