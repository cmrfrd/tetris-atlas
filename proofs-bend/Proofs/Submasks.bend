import Base
import ../Tetris/Game.bend as G
import ../Tetris/Cells.bend as C
import ../Tetris/Submasks.bend as S
import ../Tetris/Placement.bend as P
import ../Tetris/Occupancy.bend as O
import ../Tetris/RowSupport.bend as Support
import ./WordEquality.bend as WordEq
import ./Subset.bend as Subset
import ./Arithmetic.bend as A
import ./Capacity.bend as Capacity
import ./Budget.bend as Budget
import ./RowSupport.bend as RowSupport

# Membership transport retains the exact constructed word/list values.
def prefixed(+n: Nat,+values: +List<Word(n)>,+bit: Bool,+value: Word(n),member: S.WordMember(n,value,values)) ->
  S.WordMember(1n+n,WCon{bit,value},S.prefix(n,bit,values)):
  match values:
    case Nil{}: Empty.absurd(S.WordMember(1n+n,WCon{bit,value},S.prefix(n,bit,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inl{WordEq.cons(n,bit,value,head,same)}
        case Inr{rest}: Inr{prefixed(n,tail,bit,value,rest)}

def expanded_false(+n: Nat,+values: +List<Word(n)>,+value: Word(n),member: S.WordMember(n,value,values)) ->
  S.WordMember(1n+n,WCon{False{},value},S.expand(n,values)):
  match values:
    case Nil{}: Empty.absurd(S.WordMember(1n+n,WCon{False{},value},S.expand(n,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inl{WordEq.cons(n,False{},value,head,same)}
        case Inr{rest}: Inr{Inr{expanded_false(n,tail,value,rest)}}

def expanded_true(+n: Nat,+values: +List<Word(n)>,+value: Word(n),member: S.WordMember(n,value,values)) ->
  S.WordMember(1n+n,WCon{True{},value},S.expand(n,values)):
  match values:
    case Nil{}: Empty.absurd(S.WordMember(1n+n,WCon{True{},value},S.expand(n,Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inr{Inl{WordEq.cons(n,True{},value,head,same)}}
        case Inr{rest}: Inr{Inr{expanded_true(n,tail,value,rest)}}

def word_complete(+n: Nat,+value: Word(n),+allowed: Word(n),
  included: {Word.and(n,value,Word.not(n,allowed)) == Word.zero(n) : Word(n)}) ->
  S.WordMember(n,value,S.words(n,allowed)):
  match n:
    case 0n:
      match value:
        case WNil{}: Inl{{==}}
    case 1n++p:
      match value allowed:
        case WCon{False{},+at} WCon{False{},+bt}:
          prefixed(p,S.words(p,bt),False{},at,word_complete(p,at,bt,
            Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),
              Word.and(1n+p,WCon{False{},at},Word.not(1n+p,WCon{False{},bt})),Word.zero(1n+p),included)))
        case WCon{False{},+at} WCon{True{},+bt}:
          expanded_false(p,S.words(p,bt),at,word_complete(p,at,bt,
            Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),
              Word.and(1n+p,WCon{False{},at},Word.not(1n+p,WCon{True{},bt})),Word.zero(1n+p),included)))
        case WCon{True{},+at} WCon{True{},+bt}:
          expanded_true(p,S.words(p,bt),at,word_complete(p,at,bt,
            Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),
              Word.and(1n+p,WCon{True{},at},Word.not(1n+p,WCon{True{},bt})),Word.zero(1n+p),included)))
        case WCon{True{},+at} WCon{False{},+bt}:
          Empty.absurd(S.WordMember(1n+p,WCon{True{},at},S.words(1n+p,WCon{False{},bt})),
            A.false_true(Equal.sym(Bool,True{},False{},Equal.cong(Word(1n+p),Bool,word => C.bit(1n+p,word,0n),
              Word.and(1n+p,WCon{True{},at},Word.not(1n+p,WCon{False{},bt})),Word.zero(1n+p),included))))

def wrapped_member(+values: +List<Word(32n)>,+value: Word(32n),member: S.WordMember(32n,value,values)) ->
  S.Member(U32{value},S.wrap(values)):
  match values:
    case Nil{}: Empty.absurd(S.Member(U32{value},S.wrap(Nil{})),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inl{WordEq.u32(value,head,same)}
        case Inr{rest}: Inr{wrapped_member(tail,value,rest)}

def complete(+allowed: U32,+mask: U32,included: {U32.and(mask,U32.not(allowed)) == 0 : U32}) ->
  S.Member(mask,S.masks(allowed)):
  match allowed mask:
    case U32{+a} U32{+m}:
      wrapped_member(S.words(32n,a),m,word_complete(32n,m,a,
        Equal.cong(U32,Word(32n),value => Subset.bits(value),U32.and(U32{m},U32.not(U32{a})),0,included)))

# Prove every generated value is supported; then select by structural membership.
def AllSupported(+n: Nat,+allowed: Word(n),values: +List<Word(n)>) -> Type:
  match values:
    case Nil{}: Unit
    case Con{head,tail}: {Word.and(n,head,Word.not(n,allowed)) == Word.zero(n) : Word(n)} & AllSupported(n,allowed,tail)

def prefix_all(+n: Nat,+values: +List<Word(n)>,+allowed: Word(n),+bit: Bool,all: AllSupported(n,allowed,values)) ->
  AllSupported(1n+n,WCon{bit,allowed},S.prefix(n,False{},values)):
  match values:
    case Nil{}: Unit{}
    case Con{+head,+tail}:
      match all:
        case (supported,rest):
          (WordEq.cons(n,False{},Word.and(n,head,Word.not(n,allowed)),Word.zero(n),supported),prefix_all(n,tail,allowed,bit,rest))

def expand_all(+n: Nat,+values: +List<Word(n)>,+allowed: Word(n),all: AllSupported(n,allowed,values)) ->
  AllSupported(1n+n,WCon{True{},allowed},S.expand(n,values)):
  match values:
    case Nil{}: Unit{}
    case Con{+head,+tail}:
      match all:
        case (+supported,rest):
          (WordEq.cons(n,False{},Word.and(n,head,Word.not(n,allowed)),Word.zero(n),supported),
           WordEq.cons(n,False{},Word.and(n,head,Word.not(n,allowed)),Word.zero(n),supported),expand_all(n,tail,allowed,rest))

def word_all(+n: Nat,+allowed: Word(n)) -> AllSupported(n,allowed,S.words(n,allowed)):
  match n:
    case 0n: ({==},Unit{})
    case 1n++p:
      match allowed:
        case WCon{False{},+tail}: prefix_all(p,S.words(p,tail),tail,False{},word_all(p,tail))
        case WCon{True{},+tail}: expand_all(p,S.words(p,tail),tail,word_all(p,tail))

def selected(+n: Nat,+values: +List<Word(n)>,+mask: Word(n),+allowed: Word(n),
  all: AllSupported(n,allowed,values),member: S.WordMember(n,mask,values)) ->
  {Word.and(n,mask,Word.not(n,allowed)) == Word.zero(n) : Word(n)}:
  match values:
    case Nil{}: Empty.absurd({Word.and(n,mask,Word.not(n,allowed)) == Word.zero(n) : Word(n)},member)
    case Con{+head,+tail}:
      match all member:
        case (supported,rest) Inl{same}:
          %Equal.sym(Word(n),mask,head,same) : {Word.and(n,_,Word.not(n,allowed)) == Word.zero(n) : Word(n)}
          supported
        case (supported,rest) Inr{later}: selected(n,tail,mask,allowed,rest,later)

def unwrapped_member(+values: +List<Word(32n)>,+value: U32,member: S.Member(value,S.wrap(values))) ->
  S.WordMember(32n,Subset.bits(value),values):
  match values:
    case Nil{}: Empty.absurd(S.WordMember(32n,Subset.bits(value),Nil{}),member)
    case Con{+head,+tail}:
      match member:
        case Inl{same}: Inl{Equal.cong(U32,Word(32n),word => Subset.bits(word),value,U32{head},same)}
        case Inr{rest}: Inr{unwrapped_member(tail,value,rest)}

def sound(+allowed: U32,+mask: U32,member: S.Member(mask,S.masks(allowed))) ->
  {U32.and(mask,U32.not(allowed)) == 0 : U32}:
  match allowed mask:
    case U32{+a} U32{+m}:
      WordEq.u32(Word.and(32n,m,Word.not(32n,a)),Word.zero(32n),
        selected(32n,S.words(32n,a),m,a,word_all(32n,a),unwrapped_member(S.words(32n,a),U32{m},member)))

# Exact output size counts structural set bits; no native popcount assumption.
def prefix_length(+n: Nat,+values: +List<Word(n)>,+bit: Bool) ->
  {List.length(&2,Word(1n+n),S.prefix(n,bit,values)) == List.length(&2,Word(n),values) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{head,+tail}:
      Equal.cong(Nat,Nat,value => 1n+value,List.length(&2,Word(1n+n),S.prefix(n,bit,tail)),List.length(&2,Word(n),tail),prefix_length(n,tail,bit))

def expand_length(+n: Nat,+values: +List<Word(n)>) ->
  {List.length(&2,Word(1n+n),S.expand(n,values)) == Nat.mul(2n,List.length(&2,Word(n),values)) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{head,+tail}:
      Equal.trans(Nat,2n+List.length(&2,Word(1n+n),S.expand(n,tail)),2n+Nat.mul(2n,List.length(&2,Word(n),tail)),Nat.mul(2n,1n+List.length(&2,Word(n),tail)),
        Equal.cong(Nat,Nat,value => 2n+value,List.length(&2,Word(1n+n),S.expand(n,tail)),Nat.mul(2n,List.length(&2,Word(n),tail)),expand_length(n,tail)),
        Equal.sym(Nat,Nat.mul(2n,1n+List.length(&2,Word(n),tail)),2n+Nat.mul(2n,List.length(&2,Word(n),tail)),Capacity.mul_succ(2n,List.length(&2,Word(n),tail))))

def word_length(+n: Nat,+allowed: Word(n)) ->
  {List.length(&2,Word(n),S.words(n,allowed)) == Nat.pow(2n,C.count(n,allowed)) : Nat}:
  match n:
    case 0n: {==}
    case 1n++p:
      match allowed:
        case WCon{False{},+tail}:
          Equal.trans(Nat,List.length(&2,Word(1n+p),S.prefix(p,False{},S.words(p,tail))),List.length(&2,Word(p),S.words(p,tail)),Nat.pow(2n,C.count(p,tail)),
            prefix_length(p,S.words(p,tail),False{}),word_length(p,tail))
        case WCon{True{},+tail}:
          Equal.trans(Nat,List.length(&2,Word(1n+p),S.expand(p,S.words(p,tail))),Nat.mul(2n,List.length(&2,Word(p),S.words(p,tail))),Nat.mul(2n,Nat.pow(2n,C.count(p,tail))),
            expand_length(p,S.words(p,tail)),Equal.cong(Nat,Nat,value => Nat.mul(2n,value),List.length(&2,Word(p),S.words(p,tail)),Nat.pow(2n,C.count(p,tail)),word_length(p,tail)))

def wrap_length(+values: +List<Word(32n)>) ->
  {List.length(&2,U32,S.wrap(values)) == List.length(&2,Word(32n),values) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{head,+tail}:
      Equal.cong(Nat,Nat,value => 1n+value,List.length(&2,U32,S.wrap(tail)),List.length(&2,Word(32n),tail),wrap_length(tail))

def size(+allowed: U32) -> {List.length(&2,U32,S.masks(allowed)) == Nat.pow(2n,C.column_count(allowed)) : Nat}:
  match allowed:
    case U32{+bits}:
      Equal.trans(Nat,List.length(&2,U32,S.wrap(S.words(32n,bits))),List.length(&2,Word(32n),S.words(32n,bits)),Nat.pow(2n,C.count(32n,bits)),
        wrap_length(S.words(32n,bits)),word_length(32n,bits))

# Both established support constraints combine without any coordinate change.
def intersection(+n: Nat,+mask: Word(n),+a: Word(n),+b: Word(n),
  first: {Word.and(n,mask,Word.not(n,a)) == Word.zero(n) : Word(n)},
  second: {Word.and(n,mask,Word.not(n,b)) == Word.zero(n) : Word(n)}) ->
  {Word.and(n,mask,Word.not(n,Word.and(n,a,b))) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++p:
      match mask a b:
        case WCon{False{},+mt} WCon{+ah,+at} WCon{+bh,+bt}:
          WordEq.cons(p,False{},Word.and(p,mt,Word.not(p,Word.and(p,at,bt))),Word.zero(p),
            intersection(p,mt,at,bt,
              Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),Word.and(1n+p,WCon{False{},mt},Word.not(1n+p,WCon{ah,at})),Word.zero(1n+p),first),
              Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),Word.and(1n+p,WCon{False{},mt},Word.not(1n+p,WCon{bh,bt})),Word.zero(1n+p),second)))
        case WCon{True{},+mt} WCon{True{},+at} WCon{True{},+bt}:
          WordEq.cons(p,False{},Word.and(p,mt,Word.not(p,Word.and(p,at,bt))),Word.zero(p),
            intersection(p,mt,at,bt,
              Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,WCon{True{},at})),Word.zero(1n+p),first),
              Equal.cong(Word(1n+p),Word(p),word => Subset.tail(p,word),Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,WCon{True{},bt})),Word.zero(1n+p),second)))
        case WCon{True{},+mt} WCon{False{},+at} WCon{+bh,+bt}:
          Empty.absurd({Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,Word.and(1n+p,WCon{False{},at},WCon{bh,bt}))) == Word.zero(1n+p) : Word(1n+p)},
            A.false_true(Equal.sym(Bool,True{},False{},Equal.cong(Word(1n+p),Bool,word => C.bit(1n+p,word,0n),
              Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,WCon{False{},at})),Word.zero(1n+p),first))))
        case WCon{True{},+mt} WCon{True{},+at} WCon{False{},+bt}:
          Empty.absurd({Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,Word.and(1n+p,WCon{True{},at},WCon{False{},bt}))) == Word.zero(1n+p) : Word(1n+p)},
            A.false_true(Equal.sym(Bool,True{},False{},Equal.cong(Word(1n+p),Bool,word => C.bit(1n+p,word,0n),
              Word.and(1n+p,WCon{True{},mt},Word.not(1n+p,WCon{False{},bt})),Word.zero(1n+p),second))))

def u32_intersection(+mask: U32,+a: U32,+b: U32,
  first: {U32.and(mask,U32.not(a)) == 0 : U32},second: {U32.and(mask,U32.not(b)) == 0 : U32}) ->
  {U32.and(mask,U32.not(U32.and(a,b))) == 0 : U32}:
  match mask a b:
    case U32{+m} U32{+aa} U32{+bb}:
      WordEq.u32(Word.and(32n,m,Word.not(32n,Word.and(32n,aa,bb))),Word.zero(32n),intersection(32n,m,aa,bb,
        Equal.cong(U32,Word(32n),word => Subset.bits(word),U32.and(U32{m},U32.not(U32{aa})),0,first),
        Equal.cong(U32,Word(32n),word => Subset.bits(word),U32.and(U32{m},U32.not(U32{bb})),0,second)))

def actual_complete(+board: G.Board,+shape: G.Shape,+column: Nat,+normalized: {G.full_rows(board) == 0 : U32}) ->
  S.Member(G.full_rows(G.merge(board,shape,column)),S.actual(board,shape,column)):
  complete(S.support(board,shape,column),G.full_rows(G.merge(board,shape,column)),u32_intersection(G.full_rows(G.merge(board,shape,column)),
    P.merge_band(board,shape,column),O.rows(Support.sprite(board,shape,column)),Budget.new_rows_supported(board,shape,column,normalized),RowSupport.supported(board,shape,column,normalized)))

# Projection into the four-row band bounds enumeration independently of parent validity.
def projection(+n: Nat,+a: Word(n),+b: Word(n)) ->
  {Word.and(n,Word.and(n,a,b),Word.not(n,a)) == Word.zero(n) : Word(n)}:
  match n:
    case 0n: {==}
    case 1n++p:
      match a b:
        case WCon{False{},+at} WCon{False{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.and(p,at,bt),Word.not(p,at)),Word.zero(p),projection(p,at,bt))
        case WCon{False{},+at} WCon{True{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.and(p,at,bt),Word.not(p,at)),Word.zero(p),projection(p,at,bt))
        case WCon{True{},+at} WCon{False{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.and(p,at,bt),Word.not(p,at)),Word.zero(p),projection(p,at,bt))
        case WCon{True{},+at} WCon{True{},+bt}:
          WordEq.cons(p,False{},Word.and(p,Word.and(p,at,bt),Word.not(p,at)),Word.zero(p),projection(p,at,bt))

def u32_projection(+a: U32,+b: U32) -> {U32.and(U32.and(a,b),U32.not(a)) == 0 : U32}:
  match a b:
    case U32{+aa} U32{+bb}:
      WordEq.u32(Word.and(32n,Word.and(32n,aa,bb),Word.not(32n,aa)),Word.zero(32n),projection(32n,aa,bb))

def pow_bound(+n: Nat,bound: {Nat.is_le(n,4n) == True{} : Bool}) -> {Nat.is_le(Nat.pow(2n,n),16n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n: {==}
    case 5n+p: Empty.absurd({Nat.is_le(Nat.pow(2n,5n+p),16n) == True{} : Bool},A.false_true(bound))

def actual_bound(+board: G.Board,+shape: G.Shape,+column: Nat) ->
  {Nat.is_le(List.length(&2,U32,S.actual(board,shape,column)),16n) == True{} : Bool}:
  +band = P.merge_band(board,shape,column)
  +sprite = O.rows(Support.sprite(board,shape,column))
  %Equal.sym(Nat,List.length(&2,U32,S.masks(U32.and(band,sprite))),Nat.pow(2n,C.column_count(U32.and(band,sprite))),size(U32.and(band,sprite))) :
    {Nat.is_le(_,16n) == True{} : Bool}
  pow_bound(C.column_count(U32.and(band,sprite)),A.le_trans(C.column_count(U32.and(band,sprite)),C.column_count(band),4n,
    Subset.u32_count(U32.and(band,sprite),band,u32_projection(band,sprite)),Budget.band_count(P.landing_shift(G.read_window(column,board),shape))))
