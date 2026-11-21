# Auxiliary artifact keys. The game keeps its fixed ten U32 columns.
import Base
import ../Tetris/Game.bend as G
import ./Return.bend as R

# Logical 80-bit payload; a host wire format stores one byte per column.
type BoardKey is Data:
  BoardKey{a: Word(8n), b: Word(8n), c: Word(8n), d: Word(8n), e: Word(8n),
      f: Word(8n), g: Word(8n), h: Word(8n), i: Word(8n), j: Word(8n)}

def low(+n: Nat, +m: Nat, word: Word(Nat.add(n,m))) -> Word(n):
  match n:
    case 0n: WNil{}
    case 1n+p:
      WCon{head,tail} = word
      WCon{head,low(p,m,tail)}

def pad(+n: Nat, +m: Nat, word: Word(n)) -> Word(Nat.add(n,m)):
  match n:
    case 0n: Word.zero(m)
    case 1n+p:
      WCon{head,tail} = word
      WCon{head,pad(p,m,tail)}

def narrow_byte(column: U32) -> Word(8n):
  U32{word} = column
  low(8n,24n,word)

def widen_byte(byte: Word(8n)) -> U32:
  U32{pad(8n,24n,byte)}

# Internal total projection. Call pack to reject a height/bag outside the domain.
def encode(state: G.State) -> BoardKey:
  G.State{G.Board{a,b,c,d,e,f,g,h,i,j},remaining} = state
  BoardKey{narrow_byte(a),narrow_byte(b),narrow_byte(c),narrow_byte(d),narrow_byte(e),
      narrow_byte(f),narrow_byte(g),narrow_byte(h),narrow_byte(i),narrow_byte(j)}

def decode(key: BoardKey) -> G.State:
  BoardKey{a,b,c,d,e,f,g,h,i,j} = key
  G.State{G.Board{widen_byte(a),widen_byte(b),widen_byte(c),widen_byte(d),widen_byte(e),
    widen_byte(f),widen_byte(g),widen_byte(h),widen_byte(i),widen_byte(j)},0}

def pack_if(state: G.State, allowed: Bool) -> Maybe<&2,BoardKey>:
  match allowed:
    case False{}: None{}
    case True{}: Some{encode(state)}

def pack(+state: G.State) -> Maybe<&2,BoardKey>:
  pack_if(state,R.boundary(8n,state))

# A codec domain, not Game admission: full rows are permitted as raw data.
def Packed(+state: G.State, result: Maybe<&2,BoardKey>) -> Type:
  match result:
    case None{}: {R.boundary(8n,state) == False{} : Bool}
    case Some{key}:
      {decode(key) == state : G.State} & {R.boundary(8n,state) == True{} : Bool}
