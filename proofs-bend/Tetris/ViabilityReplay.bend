# Independent hard-drop replay for the four-row O/I and O/T controls.
# A key stores column zero in its low nibble, with the floor in bit zero.
import Base
import ./Game.bend as G

def lost() -> U32:
  4294967295

def column(key: U32,shift: Nat) -> U32:
  U32.and(U32.shrn(key,shift),15)

# No placed cell can reach higher than row eight. Fill the unused
# columns through that row so G.full_rows sees precisely the narrow
# board. The shape stays inside the real columns on every legal drop.
def board(+key: U32,width: U32) -> G.Board:
  e = Bool.pick(U32,U32.is_eq(width,5),column(key,16n),255)
  G.Board{column(key,0n),column(key,4n),column(key,8n),column(key,12n),e,255,255,255,255,255}

def valid(+key: U32,+width: U32) -> Bool:
  Bool.and(Bool.or(Bool.and(U32.is_eq(width,4),U32.is_lt(key,65536)),
                   Bool.and(U32.is_eq(width,5),U32.is_lt(key,1048576))),
           U32.is_zero(G.full_rows(board(key,width))))

# Discard padding and test overflow only after all actual line clears.
def encode(cleared: G.Board & Nat,width: U32) -> U32:
  (G.Board{+a,+b,+c,+d,fifth,f,g,h,i,j},count) = cleared
  +e = Bool.pick(U32,U32.is_eq(width,5),fifth,0)
  used = U32.or(U32.or(a,b),U32.or(c,U32.or(d,e)))
  key = U32.or(U32.or(a,U32.shln(b,4n)),U32.or(U32.shln(c,8n),U32.or(U32.shln(d,12n),U32.shln(e,16n))))
  Bool.pick(U32,U32.is_lt(used,16),key,lost())

# Requires a valid key and a placement inside the reduced width.
def move(+key: U32,+piece: G.Piece,+r: G.Rotation,+col: Nat,+width: U32) -> U32:
  +placed = G.merge(board(key,width),G.shape(piece,r),col)
  +mask = G.full_rows(placed)
  encode(G.clear(4n,mask,placed,0n,U32.is_zero(mask)),width)

def rotations(piece: G.Piece) -> +List<G.Rotation>:
  match piece:
    case G.O{}: [G.R0{}]
    case G.I{}: [G.R0{},G.R90{}]
    case G.T{}: [G.R0{},G.R90{},G.R180{},G.R270{}]
    case _: []

def count(width: U32,shape: G.Shape) -> Nat:
  G.Shape{a,b,c,d,span} = shape
  Nat.sub(1n+U32.to_nat(width),span)

# The sentinel must never reach the caller's membership function.
def child(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,+ctx: C,+key: U32) -> Bool:
  List.all.if(u => member(ctx,key),U32.is_ne(key,lost()))

def columns(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,
  +ctx: C,+key: U32,+piece: G.Piece,+r: G.Rotation,+width: U32,left: Nat) -> Bool:
  match left:
    case 0n: False{}
    case 1n++col:
      List.any.if(u => columns(~C,~member,ctx,key,piece,r,width,col),
        child(~C,~member,ctx,move(key,piece,r,col,width)))

def scan(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,
  +ctx: C,+key: U32,+piece: G.Piece,+width: U32,rs: +List<G.Rotation>) -> Bool:
  match rs:
    case Nil{}: False{}
    case Con{+r,rest}:
      List.any.if(u => scan(~C,~member,ctx,key,piece,width,rest),
        columns(~C,~member,ctx,key,piece,r,width,count(width,G.shape(piece,r))))

def reply(~member: U32 -> Bool,+key: U32,+piece: G.Piece,+width: U32) -> Bool:
  List.all.if(u => scan(~Unit,~(+c => +k => member(k)),Unit{},key,piece,width,rotations(piece)),valid(key,width))

type Last<-C: Data> is Data:
  Last{ctx: C,piece: G.Piece,width: U32}

def second(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,+last: Last<C>,+key: U32) -> Bool:
  Last{ctx,+piece,width} = last
  scan(~C,~member,ctx,key,piece,width,rotations(piece))

def order(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,
  +ctx: C,+key: U32,+first: G.Piece,last: G.Piece,+width: U32) -> Bool:
  scan(~Last<C>,~second(~C,~member),Last{ctx,last,width},key,first,width,rotations(first))

# Only the successor at the next refill must satisfy member. Each
# revealed first piece uniquely determines the last piece in this bag.
def recheck_with(~C: Data,~member: @+c: C -> @+key: U32 -> Bool,+ctx: C,+key: U32,+width: U32) -> Bool:
  +other = Bool.pick(G.Piece,U32.is_eq(width,4),G.I{},G.T{})
  List.all.if(u => List.all.if(v => order(~C,~member,ctx,key,other,G.O{},width),
    order(~C,~member,ctx,key,G.O{},other,width)),valid(key,width))

def recheck(~member: U32 -> Bool,+key: U32,+width: U32) -> Bool:
  recheck_with(~Unit,~(+c => +k => member(k)),Unit{},key,width)
