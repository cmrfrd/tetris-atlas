import Base
import ../Tetris/Game.bend as G
import ../Rules/Cells.bend as C
import ../Rules/Return.bend as R
import ./Arithmetic.bend as A
import ./Support.bend as Support
import ./Height.bend as Height
import ./PotentialCount.bend as Count
import ./Addition.bend as Addition
import ./Bits.bend as Bits
import ./Subset.bend as Subset

# Proof-only row views; the executable fixed-column board is unchanged.
def width(+n: Nat, columns: +List<Word(n)>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{head,rest}: 1n+width(n,rest)

def total(+n: Nat, columns: +List<Word(n)>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{head,rest}: Nat.add(C.count(n,head),total(n,rest))

def full(+n: Nat, columns: +List<Word(n)>) -> Word(n):
  match columns:
    case Nil{}: Word.not(n,Word.zero(n))
    case Con{head,rest}: Word.and(n,head,full(n,rest))

def Bounds(+n: Nat, columns: +List<Word(n)>, +limit: Nat) -> Type:
  match columns:
    case Nil{}: Unit
    case Con{head,rest}:
      {Nat.is_le(C.height(n,head),limit) == True{} : Bool} & Bounds(n,rest,limit)

def tails(+n: Nat, columns: +List<Word(1n+n)>) -> +List<Word(n)>:
  match columns:
    case Nil{}: []
    case Con{WCon{head,word},rest}: Con{word,tails(n,rest)}

def head_count(+n: Nat, columns: +List<Word(1n+n)>) -> Nat:
  match columns:
    case Nil{}: 0n
    case Con{WCon{head,word},rest}: Nat.add(C.weight(head),head_count(n,rest))

def head_full(+n: Nat, columns: +List<Word(1n+n)>) -> Bool:
  match columns:
    case Nil{}: True{}
    case Con{WCon{head,word},rest}: Bool.and(head,head_full(n,rest))

def head_bound(+n: Nat, +columns: +List<Word(1n+n)>) ->
  {Nat.is_le(head_count(n,columns),width(1n+n,columns)) == True{} : Bool}:
  match columns:
    case Nil{}: {==}
    case Con{WCon{False{},word},+rest}:
      A.le_step(head_count(n,rest),width(1n+n,rest),head_bound(n,rest))
    case Con{WCon{True{},word},rest}: head_bound(n,rest)

def nonfull_head(+n: Nat, +columns: +List<Word(1n+n)>,
  not_full: {head_full(n,columns) == False{} : Bool}) ->
  {Nat.is_le(1n+head_count(n,columns),width(1n+n,columns)) == True{} : Bool}:
  match columns:
    case Nil{}:
      Empty.absurd({Nat.is_le(1n,0n) == True{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},not_full)))
    case Con{WCon{False{},word},rest}: head_bound(n,rest)
    case Con{WCon{True{},word},rest}: nonfull_head(n,rest,not_full)

def head_limit(+n: Nat, +columns: +List<Word(1n+n)>,
  ten: {width(1n+n,columns) == 10n : Nat}, not_full: {head_full(n,columns) == False{} : Bool}) ->
  {Nat.is_le(head_count(n,columns),9n) == True{} : Bool}:
  %ten : {Nat.is_le(1n+head_count(n,columns),_) == True{} : Bool}
  nonfull_head(n,columns,not_full)

def width_tails(+n: Nat, +columns: +List<Word(1n+n)>) ->
  {width(n,tails(n,columns)) == width(1n+n,columns) : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{WCon{head,word},+rest}:
      Equal.cong(Nat,Nat,value => 1n+value,width(n,tails(n,rest)),width(1n+n,rest),width_tails(n,rest))

def full_cons(+n: Nat, +columns: +List<Word(1n+n)>) ->
  {full(1n+n,columns) == WCon{head_full(n,columns),full(n,tails(n,columns))} : Word(1n+n)}:
  match columns:
    case Nil{}: {==}
    case Con{WCon{+head,+word},+rest}:
      Equal.cong(Word(1n+n),Word(1n+n),value => Word.and(1n+n,WCon{head,word},value),
        full(1n+n,rest),WCon{head_full(n,rest),full(n,tails(n,rest))},full_cons(n,rest))

def free_head(+n: Nat, +columns: +List<Word(1n+n)>,
  free: {full(1n+n,columns) == Word.zero(1n+n) : Word(1n+n)}) ->
  {head_full(n,columns) == False{} : Bool}:
  %full_cons(n,columns) : {C.bit(1n+n,_,0n) == False{} : Bool}
  Equal.cong(Word(1n+n),Bool,value => C.bit(1n+n,value,0n),full(1n+n,columns),Word.zero(1n+n),free)

def free_tail(+n: Nat, +columns: +List<Word(1n+n)>,
  free: {full(1n+n,columns) == Word.zero(1n+n) : Word(1n+n)}) ->
  {full(n,tails(n,columns)) == Word.zero(n) : Word(n)}:
  %full_cons(n,columns) : {Subset.tail(n,_) == Word.zero(n) : Word(n)}
  Equal.cong(Word(1n+n),Word(n),value => Subset.tail(n,value),full(1n+n,columns),Word.zero(1n+n),free)

def tail_bounds(+n: Nat, +columns: +List<Word(1n+n)>, +limit: Nat,
  bounds: Bounds(1n+n,columns,1n+limit)) -> Bounds(n,tails(n,columns),limit):
  match columns:
    case Nil{}: Unit{}
    case Con{WCon{+head,+word},+rest}:
      (here,later) = bounds
      (Support.tail_bound(head,C.height(n,word),limit,here),tail_bounds(n,rest,limit,later))

def split(+n: Nat, +columns: +List<Word(1n+n)>) ->
  {total(1n+n,columns) == Nat.add(head_count(n,columns),total(n,tails(n,columns))) : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{WCon{+head,+word},+rest}:
      %Equal.sym(Nat,C.count(1n+n,WCon{head,word}),Nat.add(C.weight(head),C.count(n,word)),Count.count_cons(n,head,word)) :
        {Nat.add(_,total(1n+n,rest)) == Nat.add(Nat.add(C.weight(head),head_count(n,rest)),Nat.add(C.count(n,word),total(n,tails(n,rest)))) : Nat}
      %Equal.sym(Nat,total(1n+n,rest),Nat.add(head_count(n,rest),total(n,tails(n,rest))),split(n,rest)) :
        {Nat.add(Nat.add(C.weight(head),C.count(n,word)),_) == Nat.add(Nat.add(C.weight(head),head_count(n,rest)),Nat.add(C.count(n,word),total(n,tails(n,rest)))) : Nat}
      Addition.regroup(C.weight(head),C.count(n,word),head_count(n,rest),total(n,tails(n,rest)))

def count_zero(+n: Nat, +word: Word(n),
  low: {Nat.is_le(C.height(n,word),0n) == True{} : Bool}) -> {C.count(n,word) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+p:
      match word:
        case WCon{False{},+rest}: count_zero(p,rest,Support.false_zero(C.height(p,rest),low))
        case WCon{True{},+rest}:
          Empty.absurd({1n+C.count(p,rest) == 0n : Nat},Support.true_zero(C.height(p,rest),low))

def total_zero(+n: Nat, +columns: +List<Word(n)>, bounds: Bounds(n,columns,0n)) ->
  {total(n,columns) == 0n : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+rest}:
      (here,later) = bounds
      %Equal.sym(Nat,C.count(n,head),0n,count_zero(n,head,here)) : {Nat.add(_,total(n,rest)) == 0n : Nat}
      total_zero(n,rest,later)

def zero_width(+columns: +List<Word(0n)>) -> {total(0n,columns) == 0n : Nat}:
  match columns:
    case Nil{}: {==}
    case Con{head,rest}: zero_width(rest)

def mul_succ(+factor: Nat, +value: Nat) ->
  {Nat.mul(factor,1n+value) == Nat.add(factor,Nat.mul(factor,value)) : Nat}:
  match factor:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Nat,Nat.mul(p,1n+value),Nat.add(p,Nat.mul(p,value)),mul_succ(p,value)) :
        {1n+Nat.add(value,_) == 1n+Nat.add(p,Nat.add(value,Nat.mul(p,value))) : Nat}
      Equal.cong(Nat,Nat,result => 1n+result,Nat.add(value,Nat.add(p,Nat.mul(p,value))),
        Nat.add(p,Nat.add(value,Nat.mul(p,value))),A.add_swap(value,p,Nat.mul(p,value)))

def rows(+n: Nat, +limit: Nat, +columns: +List<Word(n)>,
  +ten: {width(n,columns) == 10n : Nat}, +free: {full(n,columns) == Word.zero(n) : Word(n)},
  bounds: Bounds(n,columns,limit)) -> {Nat.is_le(total(n,columns),Nat.mul(9n,limit)) == True{} : Bool}:
  match n:
    case 0n:
      %Equal.sym(Nat,total(0n,columns),0n,zero_width(columns)) : {Nat.is_le(_,Nat.mul(9n,limit)) == True{} : Bool}
      A.zero_le(Nat.mul(9n,limit))
    case 1n+p:
      match limit:
        case 0n:
          %Equal.sym(Nat,total(1n+p,columns),0n,total_zero(1n+p,columns,bounds)) : {Nat.is_le(_,0n) == True{} : Bool}
          {==}
        case 1n+k:
          %Equal.sym(Nat,total(1n+p,columns),Nat.add(head_count(p,columns),total(p,tails(p,columns))),split(p,columns)) :
            {Nat.is_le(_,Nat.mul(9n,1n+k)) == True{} : Bool}
          %Equal.sym(Nat,Nat.mul(9n,1n+k),Nat.add(9n,Nat.mul(9n,k)),mul_succ(9n,k)) :
            {Nat.is_le(Nat.add(head_count(p,columns),total(p,tails(p,columns))),_) == True{} : Bool}
          Count.add_both(head_count(p,columns),9n,total(p,tails(p,columns)),Nat.mul(9n,k),
            head_limit(p,columns,ten,free_head(p,columns,free)),
            rows(p,k,tails(p,columns),Equal.trans(Nat,width(p,tails(p,columns)),width(1n+p,columns),10n,width_tails(p,columns),ten),
              free_tail(p,columns,free),tail_bounds(p,columns,k,bounds)))

def bits(board: G.Board) -> +List<Word(32n)>:
  G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}} = board
  [a,b,c,d,e,f,g,h,i,j]

def width_exact(+board: G.Board) -> {width(32n,bits(board)) == 10n : Nat}:
  match board:
    case G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}}: {==}

def total_exact(+board: G.Board) -> {total(32n,bits(board)) == C.total(board) : Nat}:
  match board:
    case G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}}: {==}

def and_ones(+n: Nat, +word: Word(n)) ->
  {Word.and(n,word,Word.not(n,Word.zero(n))) == word : Word(n)}:
  match n:
    case 0n:
      match word:
        case WNil{}: {==}
    case 1n+p:
      match word:
        case WCon{False{},+rest}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{False{},value},
            Word.and(p,rest,Word.not(p,Word.zero(p))),rest,and_ones(p,rest))
        case WCon{True{},+rest}:
          Equal.cong(Word(p),Word(1n+p),value => WCon{True{},value},
            Word.and(p,rest,Word.not(p,Word.zero(p))),rest,and_ones(p,rest))

def fold(+n: Nat, columns: +List<Word(n)>, acc: Word(n)) -> Word(n):
  match columns:
    case Nil{}: acc
    case Con{head,rest}: fold(n,rest,Word.and(n,acc,head))

def fold_exact(+n: Nat, +columns: +List<Word(n)>, +acc: Word(n)) ->
  {fold(n,columns,acc) == Word.and(n,acc,full(n,columns)) : Word(n)}:
  match columns:
    case Nil{}:
      Equal.sym(Word(n),Word.and(n,acc,Word.not(n,Word.zero(n))),acc,and_ones(n,acc))
    case Con{+head,+rest}:
      Equal.trans(Word(n),fold(n,rest,Word.and(n,acc,head)),Word.and(n,Word.and(n,acc,head),full(n,rest)),
        Word.and(n,acc,Word.and(n,head,full(n,rest))),fold_exact(n,rest,Word.and(n,acc,head)),Bits.and_assoc(n,acc,head,full(n,rest)))

def word_normalized(+board: G.Board, normalized: {G.full_rows(board) == 0 : U32}) ->
  {full(32n,bits(board)) == Word.zero(32n) : Word(32n)}:
  match board:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}}:
      Equal.trans(Word(32n),full(32n,[a,b,c,d,e,f,g,h,i,j]),fold(32n,[b,c,d,e,f,g,h,i,j],a),Word.zero(32n),
        Equal.sym(Word(32n),fold(32n,[b,c,d,e,f,g,h,i,j],a),Word.and(32n,a,full(32n,[b,c,d,e,f,g,h,i,j])),fold_exact(32n,[b,c,d,e,f,g,h,i,j],a)),
        Equal.cong(U32,Word(32n),value => Subset.bits(value),
          G.full_rows(G.Board{U32{a},U32{b},U32{c},U32{d},U32{e},U32{f},U32{g},U32{h},U32{i},U32{j}}),0,normalized))

def in_max_left(+a: Nat, +b: Nat) -> {Nat.is_le(a,Nat.max(a,b)) == True{} : Bool}:
  match a b:
    case 0n value: A.zero_le(value)
    case 1n+p 0n: A.le_refl(1n+p)
    case 1n+p 1n+q: in_max_left(p,q)

def in_max_right(+a: Nat, +b: Nat) -> {Nat.is_le(b,Nat.max(a,b)) == True{} : Bool}:
  match a b:
    case 0n value: A.le_refl(value)
    case 1n+p 0n: A.zero_le(1n+p)
    case 1n+p 1n+q: in_max_right(p,q)

def max_left(+a: Nat, +b: Nat, +limit: Nat,
  bound: {Nat.is_le(Nat.max(a,b),limit) == True{} : Bool}) -> {Nat.is_le(a,limit) == True{} : Bool}:
  A.le_trans(a,Nat.max(a,b),limit,in_max_left(a,b),bound)

def max_right(+a: Nat, +b: Nat, +limit: Nat,
  bound: {Nat.is_le(Nat.max(a,b),limit) == True{} : Bool}) -> {Nat.is_le(b,limit) == True{} : Bool}:
  A.le_trans(b,Nat.max(a,b),limit,in_max_right(a,b),bound)

def from_height(+word: Word(32n), +limit: Nat,
  bound: {Nat.is_le(G.height(U32{word}),limit) == True{} : Bool}) ->
  {Nat.is_le(C.height(32n,word),limit) == True{} : Bool}:
  A.le_left(G.height(U32{word}),C.column_height(U32{word}),limit,Height.exact(U32{word}),bound)

def bounds_of_max(+board: G.Board, +limit: Nat,
  +within: {Nat.is_le(R.board_height(board),limit) == True{} : Bool}) -> Bounds(32n,bits(board),limit):
  match board:
    case G.Board{U32{+a},U32{+b},U32{+c},U32{+d},U32{+e},U32{+f},U32{+g},U32{+h},U32{+i},U32{+j}}:
      +ha = G.height(U32{a})
      +hb = G.height(U32{b})
      +hc = G.height(U32{c})
      +hd = G.height(U32{d})
      +he = G.height(U32{e})
      +hf = G.height(U32{f})
      +hg = G.height(U32{g})
      +hh = G.height(U32{h})
      +hi = G.height(U32{i})
      +hj = G.height(U32{j})
      +ab = Nat.max(ha,hb)
      +cd = Nat.max(hc,hd)
      +ef = Nat.max(he,hf)
      +gh = Nat.max(hg,hh)
      +abcd = Nat.max(ab,cd)
      +efgh = Nat.max(ef,gh)
      +left = Nat.max(abcd,efgh)
      +right = Nat.max(hi,hj)
      +left_bound = max_left(left,right,limit,within)
      +abcd_bound = max_left(abcd,efgh,limit,left_bound)
      +efgh_bound = max_right(abcd,efgh,limit,left_bound)
      +ab_bound = max_left(ab,cd,limit,abcd_bound)
      +cd_bound = max_right(ab,cd,limit,abcd_bound)
      +ef_bound = max_left(ef,gh,limit,efgh_bound)
      +gh_bound = max_right(ef,gh,limit,efgh_bound)
      +right_bound = max_right(left,right,limit,within)
      (from_height(a,limit,max_left(ha,hb,limit,ab_bound)),from_height(b,limit,max_right(ha,hb,limit,ab_bound)),
       from_height(c,limit,max_left(hc,hd,limit,cd_bound)),from_height(d,limit,max_right(hc,hd,limit,cd_bound)),
       from_height(e,limit,max_left(he,hf,limit,ef_bound)),from_height(f,limit,max_right(he,hf,limit,ef_bound)),
       from_height(g,limit,max_left(hg,hh,limit,gh_bound)),from_height(h,limit,max_right(hg,hh,limit,gh_bound)),
       from_height(i,limit,max_left(hi,hj,limit,right_bound)),from_height(j,limit,max_right(hi,hj,limit,right_bound)),Unit{})

def actual(+board: G.Board, +height: Nat, normalized: {G.full_rows(board) == 0 : U32},
  within: {Nat.is_le(R.board_height(board),height) == True{} : Bool}) ->
  {Nat.is_le(C.total(board),Nat.mul(9n,height)) == True{} : Bool}:
  %total_exact(board) : {Nat.is_le(_,Nat.mul(9n,height)) == True{} : Bool}
  rows(32n,height,bits(board),width_exact(board),word_normalized(board,normalized),bounds_of_max(board,height,within))
