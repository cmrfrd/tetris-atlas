import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoof.bend as Roof
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ../Tetris/Placement.bend as Place
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecRoofTraceRangeLaws.bend as Laws
import ./Height.bend as Height
import ./Limits.bend as Limits

def step_height(+depth: Nat,flag: Bool,+tail: Nat) ->
  {Nat.is_le(Cells.height_cons(flag,tail),1n+depth) == Nat.is_le(tail,depth) : Bool}:
  match flag tail:
    case False{} 0n: Equal.sym(Bool,Nat.is_le(0n,depth),True{},A.zero_le(depth))
    case True{} 0n: {==}
    case _ 1n+k: {==}

def zero_height(flag: Bool,tail: Nat) ->
  {Nat.is_le(Cells.height_cons(flag,tail),0n) == Bool.and(Bool.not(flag),Nat.is_le(tail,0n)) : Bool}:
  match flag tail:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case False{} 1n+k: {==}
    case True{} 1n+k: {==}

def never_lt_zero(n: Nat) -> {Nat.is_lt(n,0n) == False{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: {==}

def zero_nat(flag: Bool,tail: Nat) ->
  {Nat.is_lt(Address.with_bit(flag,tail),1n) == Bool.and(Bool.not(flag),Nat.is_lt(tail,1n)) : Bool}:
  match flag tail:
    case False{} 0n: {==}
    case True{} 0n: {==}
    case False{} 1n+k: Equal.sym(Bool,Nat.is_lt(k,0n),False{},never_lt_zero(k))
    case True{} 1n+k: {==}

def value_head(+n: Nat,flag: Bool,+tail: Word(n)) ->
  {Address.with_bit(flag,Word.to_nat(n,tail)) == Word.to_nat(1n+n,WCon{flag,tail}) : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def finish_word(+n: Nat,+bound: Nat,+limit: Nat,+flag: Bool,+tail: Word(n),
  exact: {Nat.is_le(Cells.height_cons(flag,Cells.height(n,tail)),bound) == Nat.is_lt(Address.with_bit(flag,Word.to_nat(n,tail)),limit) : Bool}) ->
  {Nat.is_le(Cells.height_cons(flag,Cells.height(n,tail)),bound) == Nat.is_lt(Word.to_nat(1n+n,WCon{flag,tail}),limit) : Bool}:
  Equal.trans(Bool,Nat.is_le(Cells.height_cons(flag,Cells.height(n,tail)),bound),Nat.is_lt(Address.with_bit(flag,Word.to_nat(n,tail)),limit),
    Nat.is_lt(Word.to_nat(1n+n,WCon{flag,tail}),limit),exact,
    Equal.cong(Nat,Bool,v => Nat.is_lt(v,limit),Address.with_bit(flag,Word.to_nat(n,tail)),Word.to_nat(1n+n,WCon{flag,tail}),value_head(n,flag,tail)))

def word_limit(+n: Nat,+depth: Nat,+word: Word(n)) ->
  {Nat.is_le(Cells.height(n,word),depth) == Nat.is_lt(Word.to_nat(n,word),Bits.word_range(depth)) : Bool}:
  match n depth word:
    case 0n d WNil{}:
      Equal.trans(Bool,Nat.is_le(0n,d),True{},Nat.is_lt(0n,Bits.word_range(d)),A.zero_le(d),
        Equal.sym(Bool,Nat.is_lt(0n,Bits.word_range(d)),True{},Address.positive_width(d)))
    case 1n++k 0n WCon{+flag,+tail}:
      +h = Cells.height(k,tail)
      +v = Word.to_nat(k,tail)
      +from = Bool.and(Bool.not(flag),Nat.is_le(h,0n))
      +to = Bool.and(Bool.not(flag),Nat.is_lt(v,1n))
      finish_word(k,0n,1n,flag,tail,Equal.trans(Bool,Nat.is_le(Cells.height_cons(flag,h),0n),from,Nat.is_lt(Address.with_bit(flag,v),1n),zero_height(flag,h),
        Equal.trans(Bool,from,to,Nat.is_lt(Address.with_bit(flag,v),1n),
          Equal.cong(Bool,Bool,value => Bool.and(Bool.not(flag),value),Nat.is_le(h,0n),Nat.is_lt(v,1n),word_limit(k,0n,tail)),
          Equal.sym(Bool,Nat.is_lt(Address.with_bit(flag,v),1n),to,zero_nat(flag,v)))))
    case 1n++k 1n++d WCon{+flag,+tail}:
      +h = Cells.height(k,tail)
      +v = Word.to_nat(k,tail)
      +limit = Bits.word_range(d)
      finish_word(k,1n+d,Nat.double(limit),flag,tail,Equal.trans(Bool,Nat.is_le(Cells.height_cons(flag,h),1n+d),Nat.is_le(h,d),Nat.is_lt(Address.with_bit(flag,v),Nat.double(limit)),
        step_height(d,flag,h),
        Equal.trans(Bool,Nat.is_le(h,d),Nat.is_lt(v,limit),Nat.is_lt(Address.with_bit(flag,v),Nat.double(limit)),
          word_limit(k,d,tail),Equal.sym(Bool,Nat.is_lt(Address.with_bit(flag,v),Nat.double(limit)),Nat.is_lt(v,limit),
            Address.compare_low(flag,v,limit)))))

def column_limit(+bits: U32,+depth: Nat) ->
  {Nat.is_le(Game.height(bits),depth) == Nat.is_lt(U32.to_nat(bits),Bits.word_range(depth)) : Bool}:
  match bits:
    case U32{+word}:
      Equal.trans(Bool,Nat.is_le(Game.height(bits),depth),Nat.is_le(Cells.height(32n,word),depth),
        Nat.is_lt(U32.to_nat(bits),Bits.word_range(depth)),
        Equal.cong(Nat,Bool,n => Nat.is_le(n,depth),Game.height(bits),Cells.height(32n,word),Height.exact(bits)),
        word_limit(32n,depth,word))

def low_bound(+value: Nat,+bound: Nat,over: {Nat.is_lt(value,bound) == False{} : Bool}) ->
  {Nat.is_le(bound,value) == True{} : Bool}:
  match value bound:
    case _ 0n: A.zero_le(value)
    case 0n 1n+k: Empty.absurd({Nat.is_le(1n+k,0n) == True{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},over)))
    case 1n+n 1n+k: low_bound(n,k,over)

def above_cut(+value: Nat,+bound: Nat,over: {Nat.is_le(1n+bound,value) == True{} : Bool}) ->
  {Nat.is_le(value,bound) == False{} : Bool}:
  match value bound:
    case 0n _: Empty.absurd({Nat.is_le(0n,bound) == False{} : Bool},A.false_true(over))
    case 1n+n 0n: {==}
    case 1n+n 1n+k: above_cut(n,k,over)

def remaining_fits(+height: Nat,+cut: Nat,+cap: Nat,fit: {Nat.is_le(height,Nat.add(cut,cap)) == True{} : Bool}) ->
  {Nat.is_le(Nat.sub(height,cut),cap) == True{} : Bool}:
  match height cut:
    case 0n _: A.zero_le(cap)
    case 1n+k 0n: fit
    case 1n+k 1n+d: remaining_fits(k,d,cap,fit)

def and_holds(+a: Bool,+b: Bool,yes: {a == True{} : Bool},also: {b == True{} : Bool}) ->
  {Bool.and(a,b) == True{} : Bool}:
  match a:
    case True{}: also
    case False{}: yes

def byte_fits(+column: U32,tall: {Nat.is_le(17n,Game.height(column)) == True{} : Bool},
  playable: {Nat.is_le(Game.height(column),20n) == True{} : Bool}) ->
  {Upper.byte_range(U32.shrn(column,12n)) == True{} : Bool}:
  +upper = U32.shrn(column,12n)
  +h = Game.height(column)
  +above = Game.height(upper)
  +code = U32.to_nat(upper)
  +offset = Nat.sub(h,12n)
  +height = Height.shrn(12n,column)
  +reverse = Equal.sym(Nat,above,offset,height)
  +low = A.le_right(5n,offset,above,reverse,A.le_sub(12n,h,5n,tall))
  +high = A.le_left(offset,above,8n,reverse,remaining_fits(h,12n,8n,playable))
  +enough = Equal.trans(Bool,Nat.is_lt(code,16n),Nat.is_le(above,4n),False{},
    Equal.sym(Bool,Nat.is_le(above,4n),Nat.is_lt(code,16n),column_limit(upper,4n)),above_cut(above,4n,low))
  +within = Equal.trans(Bool,Nat.is_lt(code,256n),Nat.is_le(above,8n),True{},
    Equal.sym(Bool,Nat.is_le(above,8n),Nat.is_lt(code,256n),column_limit(upper,8n)),high)
  and_holds(Nat.is_le(16n,code),Nat.is_lt(code,256n),low_bound(code,16n,enough),within)

def prepend_range(+column: U32,+tail: +List<U32>,
  tall: {Nat.is_le(17n,Game.height(column)) == True{} : Bool},
  playable: {Nat.is_le(Game.height(column),20n) == True{} : Bool},
  rest: {Upper.tall_bytes(Upper.shifted_layout(12n,tail)) == True{} : Bool}) ->
  {Upper.tall_bytes(Upper.shifted_layout(12n,Con{column,tail})) == True{} : Bool}:
  and_holds(Upper.byte_range(U32.shrn(column,12n)),Upper.tall_bytes(Upper.shifted_layout(12n,tail)),byte_fits(column,tall,playable),rest)

def columns_fit(+board: Game.Board,tall: Roof.Tall(17n,Cells.columns(board)),heights: Place.Heights(board)) ->
  {Upper.tall_bytes(Upper.shifted_layout(12n,Cells.columns(board))) == True{} : Bool}:
  match board:
    case Game.Board{a,b,c,d,e,f,g,h,i,j}:
      (ta,(tb,(tc,(td,(te,(tf,(tg,(th,(ti,(tj,_)))))))))) = tall
      (ha,hb,hc,hd,he,hf,hg,hh,hi,hj) = heights
      prepend_range(a,[b,c,d,e,f,g,h,i,j],ta,ha,
        prepend_range(b,[c,d,e,f,g,h,i,j],tb,hb,
          prepend_range(c,[d,e,f,g,h,i,j],tc,hc,
            prepend_range(d,[e,f,g,h,i,j],td,hd,
              prepend_range(e,[f,g,h,i,j],te,he,
                prepend_range(f,[g,h,i,j],tf,hf,
                  prepend_range(g,[h,i,j],tg,hg,
                    prepend_range(h,[i,j],th,hh,
                      prepend_range(i,[j],ti,hi,
                        prepend_range(j,[],tj,hj,{==}))))))))))

def Laws.codec_roof_live_upper_codes_fit(board,live,tall):
  columns_fit(board,tall,Limits.of_board(board,live))
