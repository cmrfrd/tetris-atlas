import Base
import ../Tetris/Game.bend as G
import ../Rules/BoundaryKey.bend as K
import ../Rules/Cells.bend as C
import ../Rules/State.bend as S
import ../Rules/Return.bend as R
import ./Arithmetic.bend as A
import ./Support.bend as Support
import ./Height.bend as Height
import ./Capacity.bend as Capacity
import ./Equality.bend as EqProof
import ./FullClear.bend as FullClear

# Scalar truncation/padding identities, independent of a fixed literal width.
def and_zero(+n: Nat, +word: Word(n)) ->
  {Word.and(n,word,Word.zero(n)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,tail,Word.zero(p)),Word.zero(p),and_zero(p,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,tail,Word.zero(p)),Word.zero(p),and_zero(p,tail))

def low_pad(+n: Nat, +m: Nat, +word: Word(n)) ->
  {K.low(n,m,K.pad(n,m,word)) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{+head,+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{head,value},
            K.low(p,m,K.pad(p,m,tail)),tail,low_pad(p,m,tail))

def mask(+n: Nat, +m: Nat) -> Word(Nat.add(n,m)):
  K.pad(n,m,Word.not(n,Word.zero(n)))

def masked(+n: Nat, +m: Nat, +word: Word(Nat.add(n,m))) ->
  {K.pad(n,m,K.low(n,m,word)) == Word.and(Nat.add(n,m),word,mask(n,m)) : Word(Nat.add(n,m))}:
  match n:
    case 0n:
      Equal.sym(Word(m),Word.and(m,word,Word.zero(m)),Word.zero(m),and_zero(m,word))
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(Nat.add(p,m)),Word(1n+Nat.add(p,m)),value => WCon{False{},value},
            K.pad(p,m,K.low(p,m,tail)),Word.and(Nat.add(p,m),tail,mask(p,m)),masked(p,m,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(Nat.add(p,m)),Word(1n+Nat.add(p,m)),value => WCon{True{},value},
            K.pad(p,m,K.low(p,m,tail)),Word.and(Nat.add(p,m),tail,mask(p,m)),masked(p,m,tail))

def byte_exact(+column: U32) ->
  {K.widen_byte(K.narrow_byte(column)) == U32.and(column,255) : U32}:
  match column:
    case U32{+word}:
      Equal.cong(Word(32n),U32,value => U32{value},K.pad(8n,24n,K.low(8n,24n,word)),
        Word.and(32n,word,mask(8n,24n)),masked(8n,24n,word))

def zero_height(+n: Nat, +word: Word(n),
  bound: {Nat.is_le(C.height(n,word),0n) == True{} : Bool}) -> {word == Word.zero(n) : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},tail,Word.zero(p),
            zero_height(p,tail,Support.false_zero(C.height(p,tail),bound)))
        case WCon{True{},+tail}:
          Empty.absurd({WCon{True{},tail} == Word.zero(1n+p) : Word(1n+p)},Support.true_zero(C.height(p,tail),bound))

def pad_low(+n: Nat, +m: Nat, +word: Word(Nat.add(n,m)),
  bound: {Nat.is_le(C.height(Nat.add(n,m),word),n) == True{} : Bool}) ->
  {K.pad(n,m,K.low(n,m,word)) == word : Word(Nat.add(n,m))}:
  match n:
    case 0n: Equal.sym(Word(m),word,Word.zero(m),zero_height(m,word,bound))
    case 1n+p:
      match word:
        case WCon{+head,+tail}:
          Equal.cong(Word(Nat.add(p,m)),Word(1n+Nat.add(p,m)),value => WCon{head,value},
            K.pad(p,m,K.low(p,m,tail)),tail,pad_low(p,m,tail,Support.tail_bound(head,C.height(Nat.add(p,m),tail),p,bound)))

def height_zero(+n: Nat) -> {C.height(n,Word.zero(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      Equal.cong(Nat,Nat,value => C.height_cons(False{},value),C.height(p,Word.zero(p)),0n,height_zero(p))

def cons_bound(head: Bool, +height: Nat, +limit: Nat,
  bound: {Nat.is_le(height,limit) == True{} : Bool}) ->
  {Nat.is_le(C.height_cons(head,height),1n+limit) == True{} : Bool}:
  match head height:
    case False{} 0n: A.zero_le(1n+limit)
    case True{} 0n: A.zero_le(limit)
    case False{} 1n+p: bound
    case True{} 1n+p: bound

def pad_height(+n: Nat, +m: Nat, +word: Word(n)) ->
  {Nat.is_le(C.height(Nat.add(n,m),K.pad(n,m,word)),n) == True{} : Bool}:
  match n:
    case 0n:
      %Equal.sym(Nat,C.height(m,Word.zero(m)),0n,height_zero(m)) : {Nat.is_le(_,0n) == True{} : Bool}
      {==}
    case 1n+p:
      match word:
        case WCon{+head,+tail}:
          cons_bound(head,C.height(Nat.add(p,m),K.pad(p,m,tail)),p,pad_height(p,m,tail))

def actual_byte_height(+byte: Word(8n)) ->
  {Nat.is_le(G.height(K.widen_byte(byte)),8n) == True{} : Bool}:
  A.le_left(C.column_height(K.widen_byte(byte)),G.height(K.widen_byte(byte)),8n,
    Equal.sym(Nat,G.height(K.widen_byte(byte)),C.column_height(K.widen_byte(byte)),Height.exact(K.widen_byte(byte))),
    pad_height(8n,24n,byte))

def max_bound(+a: Nat, +b: Nat, +limit: Nat,
  left: {Nat.is_le(a,limit) == True{} : Bool}, right: {Nat.is_le(b,limit) == True{} : Bool}) ->
  {Nat.is_le(Nat.max(a,b),limit) == True{} : Bool}:
  match a b:
    case 0n value: right
    case 1n+p 0n: left
    case 1n+p 1n+q:
      match limit:
        case 0n: Empty.absurd({Nat.is_le(Nat.max(1n+p,1n+q),0n) == True{} : Bool},A.false_true(left))
        case 1n+r: max_bound(p,q,r,left,right)

def column_round(+word: Word(32n),
  bound: {Nat.is_le(C.height(32n,word),8n) == True{} : Bool}) ->
  {K.widen_byte(K.narrow_byte(U32{word})) == U32{word} : U32}:
  Equal.cong(Word(32n),U32,value => U32{value},K.pad(8n,24n,K.low(8n,24n,word)),word,pad_low(8n,24n,word,bound))

def board_round_bounds(+board: G.Board,
  bounds: Capacity.Bounds(32n,Capacity.bits(board),8n)) ->
  {S.state_board(K.decode(K.encode(G.State{board,0}))) == board : G.Board}:
  match board:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}}:
      (ah,(bh,(ch,(dh,(eh,(fh,(gh,(hh,(ih,(jh,unit)))))))))) = bounds
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{a})),U32{a},column_round(a,ah)) :
        {G.Board{_,K.widen_byte(K.narrow_byte(U32{b})),K.widen_byte(K.narrow_byte(U32{c})),K.widen_byte(K.narrow_byte(U32{d})),K.widen_byte(K.narrow_byte(U32{e})),K.widen_byte(K.narrow_byte(U32{f})),K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{b})),U32{b},column_round(b,bh)) :
        {G.Board{U32{a},_,K.widen_byte(K.narrow_byte(U32{c})),K.widen_byte(K.narrow_byte(U32{d})),K.widen_byte(K.narrow_byte(U32{e})),K.widen_byte(K.narrow_byte(U32{f})),K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{c})),U32{c},column_round(c,ch)) :
        {G.Board{U32{a},U32{b},_,K.widen_byte(K.narrow_byte(U32{d})),K.widen_byte(K.narrow_byte(U32{e})),K.widen_byte(K.narrow_byte(U32{f})),K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{d})),U32{d},column_round(d,dh)) :
        {G.Board{U32{a},U32{b},U32{c},_,K.widen_byte(K.narrow_byte(U32{e})),K.widen_byte(K.narrow_byte(U32{f})),K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{e})),U32{e},column_round(e,eh)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},_,K.widen_byte(K.narrow_byte(U32{f})),K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{f})),U32{f},column_round(f,fh)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},_,K.widen_byte(K.narrow_byte(U32{g})),K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{g})),U32{g},column_round(g,gh)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},_,K.widen_byte(K.narrow_byte(U32{h})),K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{h})),U32{h},column_round(h,hh)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},_,K.widen_byte(K.narrow_byte(U32{i})),K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{i})),U32{i},column_round(i,ih)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},_,K.widen_byte(K.narrow_byte(U32{j}))} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      %Equal.sym(U32,K.widen_byte(K.narrow_byte(U32{j})),U32{j},column_round(j,jh)) :
        {G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},_} == G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} : G.Board}
      {==}


def board_round(+board: G.Board,
  within: {Nat.is_le(R.board_height(board),8n) == True{} : Bool}) ->
  {S.state_board(K.decode(K.encode(G.State{board,0}))) == board : G.Board}:
  board_round_bounds(board,Capacity.bounds_of_max(board,8n,within))

def reencode(+key: K.BoardKey) -> {K.encode(K.decode(key)) == key : K.BoardKey}:
  match key:
    case K.BoardKey{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,a)),a,low_pad(8n,24n,a)) :
        {K.BoardKey{_,K.low(8n,24n,K.pad(8n,24n,b)),K.low(8n,24n,K.pad(8n,24n,c)),K.low(8n,24n,K.pad(8n,24n,d)),K.low(8n,24n,K.pad(8n,24n,e)),K.low(8n,24n,K.pad(8n,24n,f)),K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,b)),b,low_pad(8n,24n,b)) :
        {K.BoardKey{a,_,K.low(8n,24n,K.pad(8n,24n,c)),K.low(8n,24n,K.pad(8n,24n,d)),K.low(8n,24n,K.pad(8n,24n,e)),K.low(8n,24n,K.pad(8n,24n,f)),K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,c)),c,low_pad(8n,24n,c)) :
        {K.BoardKey{a,b,_,K.low(8n,24n,K.pad(8n,24n,d)),K.low(8n,24n,K.pad(8n,24n,e)),K.low(8n,24n,K.pad(8n,24n,f)),K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,d)),d,low_pad(8n,24n,d)) :
        {K.BoardKey{a,b,c,_,K.low(8n,24n,K.pad(8n,24n,e)),K.low(8n,24n,K.pad(8n,24n,f)),K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,e)),e,low_pad(8n,24n,e)) :
        {K.BoardKey{a,b,c,d,_,K.low(8n,24n,K.pad(8n,24n,f)),K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,f)),f,low_pad(8n,24n,f)) :
        {K.BoardKey{a,b,c,d,e,_,K.low(8n,24n,K.pad(8n,24n,g)),K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,g)),g,low_pad(8n,24n,g)) :
        {K.BoardKey{a,b,c,d,e,f,_,K.low(8n,24n,K.pad(8n,24n,h)),K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,h)),h,low_pad(8n,24n,h)) :
        {K.BoardKey{a,b,c,d,e,f,g,_,K.low(8n,24n,K.pad(8n,24n,i)),K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,i)),i,low_pad(8n,24n,i)) :
        {K.BoardKey{a,b,c,d,e,f,g,h,_,K.low(8n,24n,K.pad(8n,24n,j))} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      %Equal.sym(Word(8n),K.low(8n,24n,K.pad(8n,24n,j)),j,low_pad(8n,24n,j)) :
        {K.BoardKey{a,b,c,d,e,f,g,h,i,_} == K.BoardKey{a,b,c,d,e,f,g,h,i,j} : K.BoardKey}
      {==}

def round_trip(+state: G.State, exhausted: {S.state_bag(state) == 0 : U32},
  within: {Nat.is_le(R.board_height(S.state_board(state)),8n) == True{} : Bool}) ->
  {K.decode(K.encode(state)) == state : G.State}:
  match state:
    case G.State{G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j},+remaining}:
      +board = {G.Board{a,b,c,d,e,f,g,h,i,j} : G.Board}
      Equal.trans(G.State,K.decode(K.encode(G.State{board,remaining})),G.State{board,0},G.State{board,remaining},
        Equal.cong(G.Board,G.State,value => G.State{value,0},S.state_board(K.decode(K.encode(G.State{board,0}))),board,board_round(board,within)),
        Equal.cong(U32,G.State,value => G.State{board,value},0,remaining,Equal.sym(U32,remaining,0,exhausted)))

def range(+key: K.BoardKey) -> {R.boundary(8n,K.decode(key)) == True{} : Bool}:
  match key:
    case K.BoardKey{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      +ha = G.height(K.widen_byte(a))
      +hb = G.height(K.widen_byte(b))
      +hc = G.height(K.widen_byte(c))
      +hd = G.height(K.widen_byte(d))
      +he = G.height(K.widen_byte(e))
      +hf = G.height(K.widen_byte(f))
      +hg = G.height(K.widen_byte(g))
      +hh = G.height(K.widen_byte(h))
      +hi = G.height(K.widen_byte(i))
      +hj = G.height(K.widen_byte(j))
      +ab = Nat.max(ha,hb)
      +cd = Nat.max(hc,hd)
      +ef = Nat.max(he,hf)
      +gh = Nat.max(hg,hh)
      +abcd = Nat.max(ab,cd)
      +efgh = Nat.max(ef,gh)
      +left = Nat.max(abcd,efgh)
      +right = Nat.max(hi,hj)
      max_bound(left,right,8n,
        max_bound(abcd,efgh,8n,max_bound(ab,cd,8n,max_bound(ha,hb,8n,actual_byte_height(a),actual_byte_height(b)),max_bound(hc,hd,8n,actual_byte_height(c),actual_byte_height(d))),
          max_bound(ef,gh,8n,max_bound(he,hf,8n,actual_byte_height(e),actual_byte_height(f)),max_bound(hg,hh,8n,actual_byte_height(g),actual_byte_height(h)))),
        max_bound(hi,hj,8n,actual_byte_height(i),actual_byte_height(j)))

def accepted_round_trip(+state: G.State, +accepted: {R.boundary(8n,state) == True{} : Bool}) ->
  {K.decode(K.encode(state)) == state : G.State}:
  match state:
    case G.State{+board,+remaining}:
      +height = Nat.is_le(R.board_height(board),8n)
      +zero = EqProof.and_left(U32.is_zero(remaining),height,accepted)
      within = EqProof.and_right(U32.is_zero(remaining),height,accepted)
      round_trip(G.State{board,remaining},FullClear.zero_true(remaining,zero),within)

def pack_if_exact(+state: G.State, allowed: Bool, +observed: {R.boundary(8n,state) == allowed : Bool}) ->
  K.Packed(state,K.pack_if(state,allowed)):
  match allowed:
    case False{}: observed
    case True{}: (accepted_round_trip(state,observed),observed)

def pack_exact(+state: G.State) -> K.Packed(state,K.pack(state)):
  pack_if_exact(state,R.boundary(8n,state),{==})
