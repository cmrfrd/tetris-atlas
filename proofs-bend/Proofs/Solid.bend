import Base
import ../Tetris/Game.bend as G
import ../Rules/Solid.bend as S
import ../Rules/Return.bend as R
import ./Bits.bend as B

def and_self(+n: Nat, +word: Word(n)) -> {Word.and(n,word,word) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},Word.and(p,tail,tail),tail,and_self(p,tail))
        case WCon{True{},+tail}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},Word.and(p,tail,tail),tail,and_self(p,tail))

def zero_test(+n: Nat, word: Word(n)) -> Bool:
  Cmp.is_eq(Word.cmp(n,word,Word.zero(n)))

def zero_pick(+bit: Bool) -> {Cmp.is_eq(Bool.pick(Cmp,bit,GT{},EQ{})) == Bool.not(bit) : Bool}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def zeros_spec(+n: Nat, +word: Word(n)) -> {Bool.not(B.nonzero(n,word)) == S.zero_bits(n,word) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},tail}: zeros_spec(p,tail)
        case WCon{True{},tail}: {==}

def zero_exact(+n: Nat, +word: Word(n)) -> {zero_test(n,word) == S.zero_bits(n,word) : Bool}:
  Equal.trans(Bool,zero_test(n,word),Cmp.is_eq(Bool.pick(Cmp,B.nonzero(n,word),GT{},EQ{})),S.zero_bits(n,word),
    Equal.cong(Cmp,Bool,value => Cmp.is_eq(value),Word.cmp(n,word,Word.zero(n)),
      Bool.pick(Cmp,B.nonzero(n,word),GT{},EQ{}),B.cmp_zero(n,word)),
    Equal.trans(Bool,Cmp.is_eq(Bool.pick(Cmp,B.nonzero(n,word),GT{},EQ{})),Bool.not(B.nonzero(n,word)),S.zero_bits(n,word),
      zero_pick(B.nonzero(n,word)),zeros_spec(n,word)))

def fin_same(+cmp: Cmp) -> {Word.cmp.fin(False{},False{},cmp) == cmp : Cmp}:
  match cmp:
    case LT{}: {==}
    case EQ{}: {==}
    case GT{}: {==}

def head_zero(+n: Nat, +word: Word(n)) -> {zero_test(1n+n,WCon{False{},word}) == zero_test(n,word) : Bool}:
  Equal.cong(Cmp,Bool,value => Cmp.is_eq(value),Word.cmp.fin(False{},False{},Word.cmp(n,word,Word.zero(n))),
    Word.cmp(n,word,Word.zero(n)),fin_same(Word.cmp(n,word,Word.zero(n))))

def bits(+n: Nat, +word: Word(n)) -> {zero_test(n,Word.and(n,word,Word.inc(n,word))) == S.prefix_bits(n,word) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+tail}:
          %Equal.sym(Word(p),Word.and(p,tail,tail),tail,and_self(p,tail)) :
            {zero_test(1n+p,WCon{False{},_}) == S.zero_bits(p,tail) : Bool}
          Equal.trans(Bool,zero_test(1n+p,WCon{False{},tail}),zero_test(p,tail),S.zero_bits(p,tail),head_zero(p,tail),zero_exact(p,tail))
        case WCon{True{},+tail}:
          Equal.trans(Bool,zero_test(1n+p,WCon{False{},Word.and(p,tail,Word.inc(p,tail))}),
            zero_test(p,Word.and(p,tail,Word.inc(p,tail))),S.prefix_bits(p,tail),
            head_zero(p,Word.and(p,tail,Word.inc(p,tail))),bits(p,tail))

def column(+column: U32) -> {S.column(column) == S.column_prefix(column) : Bool}:
  match column:
    case U32{word}: bits(32n,word)

def columns(+board: G.Board) -> {S.columns(board) == S.prefixes(board) : Bool}:
  match board:
    case G.Board{+a,+b,+c,+d,+e,+f,+g,+h,+i,+j}:
      %Equal.sym(Bool,S.column(a),S.column_prefix(a),column(a)) :
        {Bool.and(_,Bool.and(S.column(b),Bool.and(S.column(c),Bool.and(S.column(d),Bool.and(S.column(e),Bool.and(S.column(f),Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(b),S.column_prefix(b),column(b)) :
        {Bool.and(S.column_prefix(a),Bool.and(_,Bool.and(S.column(c),Bool.and(S.column(d),Bool.and(S.column(e),Bool.and(S.column(f),Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(c),S.column_prefix(c),column(c)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(_,Bool.and(S.column(d),Bool.and(S.column(e),Bool.and(S.column(f),Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(d),S.column_prefix(d),column(d)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(_,Bool.and(S.column(e),Bool.and(S.column(f),Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(e),S.column_prefix(e),column(e)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(_,Bool.and(S.column(f),Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(f),S.column_prefix(f),column(f)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(S.column_prefix(e),Bool.and(_,Bool.and(S.column(g),Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(g),S.column_prefix(g),column(g)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(S.column_prefix(e),Bool.and(S.column_prefix(f),Bool.and(_,Bool.and(S.column(h),Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(h),S.column_prefix(h),column(h)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(S.column_prefix(e),Bool.and(S.column_prefix(f),Bool.and(S.column_prefix(g),Bool.and(_,Bool.and(S.column(i),S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(i),S.column_prefix(i),column(i)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(S.column_prefix(e),Bool.and(S.column_prefix(f),Bool.and(S.column_prefix(g),Bool.and(S.column_prefix(h),Bool.and(_,S.column(j)))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      %Equal.sym(Bool,S.column(j),S.column_prefix(j),column(j)) :
        {Bool.and(S.column_prefix(a),Bool.and(S.column_prefix(b),Bool.and(S.column_prefix(c),Bool.and(S.column_prefix(d),Bool.and(S.column_prefix(e),Bool.and(S.column_prefix(f),Bool.and(S.column_prefix(g),Bool.and(S.column_prefix(h),Bool.and(S.column_prefix(i),_))))))))) == S.prefixes(G.Board{a,b,c,d,e,f,g,h,i,j}) : Bool}
      {==}

def boundary(+height: Nat, +board: G.Board, +remaining: U32) ->
  {R.target(R.SolidBoundary{height},G.State{board,remaining}) ==
    Bool.and(R.boundary(height,G.State{board,remaining}),S.prefixes(board)) : Bool}:
  Equal.cong(Bool,Bool,value => Bool.and(R.boundary(height,G.State{board,remaining}),value),
    S.columns(board),S.prefixes(board),columns(board))
