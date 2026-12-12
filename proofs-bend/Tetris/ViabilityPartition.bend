# A finite laboratory for class-based viability. The two games use four
# rows, no preview and either O/I at width four or O/T at width five.
# The bag after the first reveal contains exactly the other piece.
import Base
import ./Game.bend as G

type Game is Data:
  SquaresAndLines{}
  SquaresAndTees{}

type Feature is Data:
  Skyline{}
  BuriedRows{mask: U32}
  Locations{mask: U32}
  Holes{}
  Concrete{}
  Paired{}
  Separation{}

type Timing is Data:
  Refill{}
  EveryDraw{}

type Bound is Data:
  Lower{}
  Upper{}

type Task is Data:
  Task{game: Game,feature: Feature,timing: Timing,bound: Bound}

# Each key packs one four-bit column per nibble, floor in the low bit.
def depth(game: Game) -> Nat:
  match game:
    case SquaresAndLines{}: 16n
    case SquaresAndTees{}: 20n

def width(game: Game) -> Nat:
  match game:
    case SquaresAndLines{}: 4n
    case SquaresAndTees{}: 5n

def slots(game: Game) -> Nat:
  Nat.pow(2n,depth(game))

def column(key: U32,offset: Nat) -> U32:
  U32.and(U32.shrn(key,offset),15)

def board(+bits: U32) -> G.Board:
  G.Board{column(bits,0n),column(bits,4n),column(bits,8n),column(bits,12n),column(bits,16n),0,0,0,0,0}

def encode(a: U32,b: U32,c: U32,d: U32,e: U32) -> U32:
  U32.or(U32.or(a,U32.shln(b,4n)),U32.or(U32.shln(c,8n),U32.or(U32.shln(d,12n),U32.shln(e,16n))))

def full_rows(game: Game,a: U32,b: U32,c: U32,d: U32,e: U32) -> U32:
  match game:
    case SquaresAndLines{}: U32.and(U32.and(a,b),U32.and(c,d))
    case SquaresAndTees{}: U32.and(U32.and(a,b),U32.and(c,U32.and(d,e)))

def normalized(game: Game,b: G.Board) -> Bool:
  G.Board{a,b,c,d,e,f,g,h,i,j} = b
  U32.is_zero(full_rows(game,a,b,c,d,e))

# Extend a base-five skyline one column at a time. A missing bit below
# the height of any column sets the corresponding buried-row flag.
def digit(acc: U32,x: U32) -> U32:
  U32.add(U32.mul(5,acc),U32.from_nat(G.height(x)))

def holes(+x: U32) -> U32:
  U32.xor(U32.sub(U32.shln(1,G.height(x)),1),x)

def skyline(+a: U32,+b: U32,+c: U32,+d: U32,+e: U32) -> U32:
  digit(digit(digit(digit(digit(0,e),d),c),b),a)

def buried(a: U32,b: U32,c: U32,d: U32,e: U32) -> U32:
  U32.or(U32.or(holes(a),holes(b)),U32.or(holes(c),U32.or(holes(d),holes(e))))

# Preserve the skyline and the selected rows in each column. Fill every
# unobserved hole to get one canonical class ID, not a playable board.
def project(+x: U32,mask: U32) -> U32:
  U32.or(x,U32.and(holes(x),U32.not(mask)))

# Paired and Separation are calibration partitions, never discovery inputs.
def feature(f: Feature,+key: U32,b: G.Board) -> U32:
  match f b:
    case Concrete{} _: key
    case Skyline{} G.Board{a,b,c,d,e,f,g,h,i,j}: skyline(a,b,c,d,e)
    case BuriedRows{mask} G.Board{+a,+b,+c,+d,+e,f,g,h,i,j}:
      U32.or(U32.shln(skyline(a,b,c,d,e),3n),U32.and(buried(a,b,c,d,e),mask))
    case Locations{+mask} G.Board{a,b,c,d,e,f,g,h,i,j}:
      encode(project(a,mask),project(b,mask),project(c,mask),project(d,mask),project(e,mask))
    case Holes{} G.Board{+a,+b,+c,+d,+e,f,g,h,i,j}:
      U32.or(U32.shl(skyline(a,b,c,d,e)),Bool.to_u32(U32.is_ne(buried(a,b,c,d,e),0)))
    case Paired{} G.Board{a,b,c,d,e,f,g,h,i,j}:
      Bool.to_u32(Bool.and(U32.is_eq(a,b),U32.is_eq(c,d)))
    case Separation{} _: Bool.to_u32(Bool.or(U32.is_zero(key),U32.is_eq(key,3891)))

# Membership bits at a concrete board. Only the refill bit is stored in
# refill mode. The other two bits describe the corresponding last draw.
def refill() -> U32:
  1

def only_square() -> U32:
  2

def only_other() -> U32:
  4

def mask(t: Timing) -> U32:
  match t:
    case Refill{}: refill()
    case EveryDraw{}: U32.or(refill(),U32.or(only_square(),only_other()))

# A packed class entry counts concrete boards above its three mask bits.
def count_unit() -> U32:
  U32.inc(mask(EveryDraw{}))

def population(entry: U32) -> U32:
  U32.shrn(entry,3n)

def flags(entry: U32) -> U32:
  U32.and(entry,mask(EveryDraw{}))

def class_depth(+game: Game,f: Feature) -> Nat:
  match f:
    case Skyline{}: 1n+U32.log2(U32.pow(5,width(game)))
    case Holes{}: 2n+U32.log2(U32.pow(5,width(game)))
    case Paired{}: 1n
    case Separation{}: 1n
    case BuriedRows{bits}: 4n+U32.log2(U32.pow(5,width(game)))
    case Locations{mask}: depth(game)
    case Concrete{}: depth(game)

def parse_game(name: String) -> Maybe<&2,Game>:
  match name:
    case "oi": Some{SquaresAndLines{}}
    case "ot": Some{SquaresAndTees{}}
    case _: None{}

def row_mask(locations: Bool,n: Maybe<&2,Nat>) -> Maybe<&2,Feature>:
  match n:
    case None{}: None{}
    case Some{0n}: None{}
    case Some{1n++k}:
      +bits = U32.from_nat(1n+k)
      f = Bool.pick(Feature,locations,Locations{bits},BuriedRows{bits})
      Bool.pick(Maybe<&2,Feature>,Nat.is_lt(k,7n),Some{f},None{})

def parse_feature(s: String,control: Bool) -> Maybe<&2,Feature>:
  match s:
    case "skyline": Some{Skyline{}}
    case "holes": Some{Holes{}}
    case "concrete": Some{Concrete{}}
    case "paired": Bool.pick(Maybe<&2,Feature>,control,Some{Paired{}},None{})
    case "separation": Bool.pick(Maybe<&2,Feature>,control,Some{Separation{}},None{})
    case +name:
      +locations = String.starts_with(name,"cells")
      row_mask(locations,Nat.read(Bool.pick(String,locations,String.drop(name,5n),name)))
