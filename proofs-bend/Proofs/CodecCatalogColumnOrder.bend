import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/Cells.bend as Cells
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./WordEquality.bend as WordEq

def and_swap(c: Bool,a: Bool,b: Bool) -> {Bool.and(Bool.and(c,b),a) == Bool.and(Bool.and(c,a),b) : Bool}:
  match c a b:
    case False{} _ _: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def or_swap(c: Bool,a: Bool,b: Bool) -> {Bool.or(Bool.or(c,b),a) == Bool.or(Bool.or(c,a),b) : Bool}:
  match c a b:
    case True{} _ _: {==}
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}

def nested_and(n: Nat,a: Word(n),b: Word(n),c: Word(n)) ->
  {Word.and(n,Word.and(n,c,b),a) == Word.and(n,Word.and(n,c,a),b) : Word(n)}:
  match n a b c:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n++k WCon{+i,+x} WCon{+j,+y} WCon{+h,+z}:
      +a = Word.and(k,Word.and(k,z,y),x)
      +b = Word.and(k,Word.and(k,z,x),y)
      Equal.trans(Word(1n+k),WCon{Bool.and(Bool.and(h,j),i),a},WCon{Bool.and(Bool.and(h,i),j),a},WCon{Bool.and(Bool.and(h,i),j),b},
        Equal.cong(Bool,Word(1n+k),bit => WCon{bit,a},Bool.and(Bool.and(h,j),i),Bool.and(Bool.and(h,i),j),and_swap(h,i,j)),
        WordEq.cons(k,Bool.and(Bool.and(h,i),j),a,b,nested_and(k,x,y,z)))

def nested_or(n: Nat,a: Word(n),b: Word(n),c: Word(n)) ->
  {Word.or(n,Word.or(n,c,b),a) == Word.or(n,Word.or(n,c,a),b) : Word(n)}:
  match n a b c:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n++k WCon{+i,+x} WCon{+j,+y} WCon{+h,+z}:
      +a = Word.or(k,Word.or(k,z,y),x)
      +b = Word.or(k,Word.or(k,z,x),y)
      Equal.trans(Word(1n+k),WCon{Bool.or(Bool.or(h,j),i),a},WCon{Bool.or(Bool.or(h,i),j),a},WCon{Bool.or(Bool.or(h,i),j),b},
        Equal.cong(Bool,Word(1n+k),bit => WCon{bit,a},Bool.or(Bool.or(h,j),i),Bool.or(Bool.or(h,i),j),or_swap(h,i,j)),
        WordEq.cons(k,Bool.or(Bool.or(h,i),j),a,b,nested_or(k,x,y,z)))

def and_masks(a: U32,b: U32,c: U32) ->
  {U32.and(U32.and(c,b),a) == U32.and(U32.and(c,a),b) : U32}:
  match a b c:
    case U32{+x} U32{+y} U32{+z}:
      WordEq.u32(Word.and(32n,Word.and(32n,z,y),x),Word.and(32n,Word.and(32n,z,x),y),nested_and(32n,x,y,z))

def or_masks(a: U32,b: U32,c: U32) ->
  {U32.or(U32.or(c,b),a) == U32.or(U32.or(c,a),b) : U32}:
  match a b c:
    case U32{+x} U32{+y} U32{+z}:
      WordEq.u32(Word.or(32n,Word.or(32n,z,y),x),Word.or(32n,Word.or(32n,z,x),y),nested_or(32n,x,y,z))

def add(+column: U32,stats: Catalog.BoardStats) -> Catalog.BoardStats:
  Catalog.add_column(column,Cells.column_count(column),stats)

def swap_suffix(+a: Nat,+b: Nat,+before: Nat) ->
  {Nat.add(Nat.add(before,b),a) == Nat.add(Nat.add(before,a),b) : Nat}:
  +ba = Nat.add(b,a)
  +ab = Nat.add(a,b)
  Equal.trans(Nat,Nat.add(Nat.add(before,b),a),Nat.add(before,ba),Nat.add(Nat.add(before,a),b),
    A.add_assoc(before,b,a),
    Equal.trans(Nat,Nat.add(before,ba),Nat.add(before,ab),Nat.add(Nat.add(before,a),b),
      Equal.cong(Nat,Nat,Nat.add(before),ba,ab,A.add_comm(b,a)),
      Equal.sym(Nat,Nat.add(Nat.add(before,a),b),Nat.add(before,ab),A.add_assoc(before,a,b))))

def swap_add(+a: U32,+b: U32,stats: Catalog.BoardStats) ->
  {add(a,add(b,stats)) == add(b,add(a,stats)) : Catalog.BoardStats}:
  match stats:
    case Catalog.Stats{+common,+used,+cells,+holes}:
      +x = Cells.column_count(a)
      +y = Cells.column_count(b)
      +hx = Nat.sub(Game.height(a),x)
      +hy = Nat.sub(Game.height(b),y)
      +common_b = U32.and(U32.and(common,a),b)
      +used_b = U32.or(U32.or(used,a),b)
      +cells_b = Nat.add(Nat.add(cells,x),y)
      +holes_b = Nat.add(Nat.add(holes,hx),hy)
      %and_masks(b,a,common) :
        {Catalog.Stats{_,U32.or(U32.or(used,b),a),Nat.add(Nat.add(cells,y),x),Nat.add(Nat.add(holes,hy),hx)} ==
          Catalog.Stats{common_b,used_b,cells_b,holes_b} : Catalog.BoardStats}
      %or_masks(b,a,used) :
        {Catalog.Stats{common_b,_,Nat.add(Nat.add(cells,y),x),Nat.add(Nat.add(holes,hy),hx)} ==
          Catalog.Stats{common_b,used_b,cells_b,holes_b} : Catalog.BoardStats}
      %swap_suffix(y,x,cells) :
        {Catalog.Stats{common_b,used_b,_,Nat.add(Nat.add(holes,hy),hx)} ==
          Catalog.Stats{common_b,used_b,cells_b,holes_b} : Catalog.BoardStats}
      %swap_suffix(hy,hx,holes) :
        {Catalog.Stats{common_b,used_b,cells_b,_} == Catalog.Stats{common_b,used_b,cells_b,holes_b} : Catalog.BoardStats}
      {==}

def fold(columns: +List<U32>,stats: Catalog.BoardStats) -> Catalog.BoardStats:
  match columns:
    case Nil{}: stats
    case Con{head,tail}: add(head,fold(tail,stats))

def commute_fold(+column: U32,columns: +List<U32>,+stats: Catalog.BoardStats) ->
  {fold(columns,add(column,stats)) == add(column,fold(columns,stats)) : Catalog.BoardStats}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +end = fold(tail,stats)
      +start = fold(tail,add(column,stats))
      Equal.trans(Catalog.BoardStats,add(head,start),add(head,add(column,end)),add(column,add(head,end)),
        Equal.cong(Catalog.BoardStats,Catalog.BoardStats,value => add(head,value),start,add(column,end),commute_fold(column,tail,stats)),
        swap_add(head,column,end))

def reversed(columns: +List<U32>,+acc: +List<U32>) ->
  {Catalog.measure(List.reverse.go(&2,U32,columns,acc)) == fold(columns,Catalog.measure(acc)) : Catalog.BoardStats}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +input = Catalog.measure(acc)
      Equal.trans(Catalog.BoardStats,Catalog.measure(List.reverse.go(&2,U32,tail,Con{head,acc})),
        fold(tail,add(head,input)),add(head,fold(tail,input)),reversed(tail,Con{head,acc}),commute_fold(head,tail,input))

def initial_fold(columns: +List<U32>) ->
  {fold(columns,Catalog.measure([])) == Catalog.measure(columns) : Catalog.BoardStats}:
  match columns:
    case Nil{}: {==}
    case Con{+head,+tail}:
      Equal.cong(Catalog.BoardStats,Catalog.BoardStats,value => add(head,value),
        fold(tail,Catalog.measure([])),Catalog.measure(tail),initial_fold(tail))

def measure_reverse(+columns: +List<U32>) ->
  {Catalog.measure(List.reverse(&2,U32,columns)) == Catalog.measure(columns) : Catalog.BoardStats}:
  Equal.trans(Catalog.BoardStats,Catalog.measure(List.reverse(&2,U32,columns)),fold(columns,Catalog.measure([])),Catalog.measure(columns),
    reversed(columns,[]),initial_fold(columns))
