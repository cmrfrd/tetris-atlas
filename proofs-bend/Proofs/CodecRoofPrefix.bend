import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecRoofPrefixLaws.bend as Laws
import ./CodecRoofUnion.bend as Union
import ./CodecRoofUnionLaws.bend as Mask
import ./Equality.bend as Eq
import ./FilterIndex.bend as Index
import ./WordEquality.bend as WordEq

def marker(n: Nat, row: Nat) -> Word(n):
  match n row:
    case 0n _: WNil{}
    case 1n+k 0n: WCon{True{},Word.zero(k)}
    case 1n+k 1n+i: WCon{False{},marker(k,i)}

def put_false(+n: Nat, +word: Word(n)) -> {Word.shl.put(n,False{},word) == Word.shl(n,word) : Word(n)}:
  match n word:
    case 0n WNil{}: {==}
    case 1n+k WCon{_,_}: {==}

def put_zero(+n: Nat, +bit: Bool) ->
  {Word.shl.put(n,bit,Word.zero(n)) == Bool.pick(Word(n),bit,marker(n,0n),Word.zero(n)) : Word(n)}:
  match n bit:
    case 0n False{}: {==}
    case 0n True{}: {==}
    case 1n+k False{}:
      WordEq.cons(k,False{},Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),put_zero(k,False{}))
    case 1n+k True{}:
      WordEq.cons(k,True{},Word.shl.put(k,False{},Word.zero(k)),Word.zero(k),put_zero(k,False{}))

def move_marker(+n: Nat, +row: Nat) -> {Word.shl(n,marker(n,row)) == marker(n,1n+row) : Word(n)}:
  match n row:
    case 0n _: {==}
    case 1n+k 0n:
      WordEq.cons(k,False{},Word.shl.put(k,True{},Word.zero(k)),marker(k,0n),put_zero(k,True{}))
    case 1n+k 1n+i:
      +start = Word.shl.put(k,False{},marker(k,i))
      +mid = Word.shl(k,marker(k,i))
      +end = marker(k,1n+i)
      WordEq.cons(k,False{},start,end,Equal.trans(Word(k),start,mid,end,put_false(k,marker(k,i)),move_marker(k,i)))

def shift_marker(+row: Nat) -> {U32.shln(1,row) == U32{marker(32n,row)} : U32}:
  match row:
    case 0n: {==}
    case 1n+i:
      +start = U32.shl(U32.shln(1,i))
      +mid = U32.shl(U32{marker(32n,i)})
      Equal.trans(U32,start,mid,U32{marker(32n,1n+i)},
        Equal.cong(U32,U32,U32.shl,U32.shln(1,i),U32{marker(32n,i)},shift_marker(i)),
        WordEq.u32(Word.shl(32n,marker(32n,i)),marker(32n,1n+i),move_marker(32n,i)))

def expected_mask(+n: Nat, +i: Nat, filled: Bool) -> Word(n):
  match filled:
    case False{}: Word.zero(n)
    case True{}: marker(n,i)

def head_matches(+actual: Bool, +filled: Bool, +tail: Cmp, eq: {Cmp.is_eq(tail) == True{} : Bool}) ->
  {Cmp.is_eq(Word.cmp.fin(actual,filled,tail)) == Laws.agrees(filled,actual) : Bool}:
  match actual filled:
    case False{} False{}:
      Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(False{},False{},tail)),Cmp.is_eq(tail),True{},
        Eq.cmp_equal_heads(False{},tail),eq)
    case False{} True{}: Eq.cmp_different_heads(False{},tail)
    case True{} False{}: Eq.cmp_different_heads(True{},tail)
    case True{} True{}:
      Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(True{},True{},tail)),Cmp.is_eq(tail),True{},
        Eq.cmp_equal_heads(True{},tail),eq)

def zero_tail(+n: Nat, +bits: Word(n)) ->
  {Cmp.is_eq(Word.cmp(n,Word.and(n,bits,Word.zero(n)),Word.zero(n))) == True{} : Bool}:
  %Equal.sym(Word(n),Word.and(n,bits,Word.zero(n)),Word.zero(n),Bits.and_zero_right(n,bits)) :
    {Cmp.is_eq(Word.cmp(n,_,Word.zero(n))) == True{} : Bool}
  Eq.word_refl(n,Word.zero(n))

def and_true(bit: Bool) -> {Bool.and(bit,True{}) == bit : Bool}:
  match bit:
    case True{}: {==}
    case False{}: {==}

def and_false(bit: Bool) -> {Bool.and(bit,False{}) == False{} : Bool}:
  match bit:
    case True{}: {==}
    case False{}: {==}

def later(+n: Nat,+head: Bool,+tail: Word(n),+i: Nat,+filled: Bool,
  same: {Cmp.is_eq(Word.cmp(n,Word.and(n,tail,marker(n,i)),expected_mask(n,i,filled))) ==
    Laws.agrees(filled,Cells.bit(n,tail,i)) : Bool}) ->
  {Cmp.is_eq(Word.cmp.fin(Bool.and(head,False{}),False{},Word.cmp(n,Word.and(n,tail,marker(n,i)),expected_mask(n,i,filled)))) ==
    Laws.agrees(filled,Cells.bit(n,tail,i)) : Bool}:
  +c = Word.cmp(n,Word.and(n,tail,marker(n,i)),expected_mask(n,i,filled))
  %Equal.sym(Bool,Bool.and(head,False{}),False{},and_false(head)) :
    {Cmp.is_eq(Word.cmp.fin(_,False{},c)) == Laws.agrees(filled,Cells.bit(n,tail,i)) : Bool}
  Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(False{},False{},c)),Cmp.is_eq(c),Laws.agrees(filled,Cells.bit(n,tail,i)),
    Eq.cmp_equal_heads(False{},c),same)

def impossible_row(i: Nat, within: {Nat.is_lt(i,0n) == True{} : Bool}) -> Empty:
  match i:
    case 0n: A.false_true(within)
    case 1n+k: A.false_true(within)

def row_compare(+n: Nat, +bits: Word(n), +i: Nat, +filled: Bool, within: {Nat.is_lt(i,n) == True{} : Bool}) ->
  {Cmp.is_eq(Word.cmp(n,Word.and(n,bits,marker(n,i)),expected_mask(n,i,filled))) ==
    Laws.agrees(filled,Cells.bit(n,bits,i)) : Bool}:
  match n bits i filled:
    case 0n WNil{} _ _:
      Empty.absurd({Cmp.is_eq(Word.cmp(0n,Word.and(0n,bits,marker(0n,i)),expected_mask(0n,i,filled))) ==
        Laws.agrees(filled,Cells.bit(0n,bits,i)) : Bool},impossible_row(i,within))
    case 1n+k WCon{+head,+tail} 0n False{}:
      %Equal.sym(Bool,Bool.and(head,True{}),head,and_true(head)) :
        {Cmp.is_eq(Word.cmp.fin(_,False{},Word.cmp(k,Word.and(k,tail,Word.zero(k)),Word.zero(k)))) ==
          Laws.agrees(False{},head) : Bool}
      head_matches(head,False{},Word.cmp(k,Word.and(k,tail,Word.zero(k)),Word.zero(k)),zero_tail(k,tail))
    case 1n+k WCon{+head,+tail} 0n True{}:
      %Equal.sym(Bool,Bool.and(head,True{}),head,and_true(head)) :
        {Cmp.is_eq(Word.cmp.fin(_,True{},Word.cmp(k,Word.and(k,tail,Word.zero(k)),Word.zero(k)))) ==
          Laws.agrees(True{},head) : Bool}
      head_matches(head,True{},Word.cmp(k,Word.and(k,tail,Word.zero(k)),Word.zero(k)),zero_tail(k,tail))
    case 1n+k WCon{+head,+tail} 1n+j False{}: later(k,head,tail,j,False{},row_compare(k,tail,j,False{},within))
    case 1n+k WCon{+head,+tail} 1n+j True{}: later(k,head,tail,j,True{},row_compare(k,tail,j,True{},within))


def and_comm(a: Bool, b: Bool) -> {Bool.and(a,b) == Bool.and(b,a) : Bool}:
  match a b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def cleared(+bits: U32) -> {U32.and(bits,0) == 0 : U32}:
  match bits:
    case U32{w}: WordEq.u32(Word.and(32n,w,Word.zero(32n)),Word.zero(32n),Bits.and_zero_right(32n,w))

def wildcard(+bits: U32) -> {Laws.fits(bits,Count.Fixed{0,0}) == True{} : Bool}:
  %Equal.sym(U32,U32.and(bits,0),0,cleared(bits)) :
    {Bool.and(U32.is_eq(_,0),U32.is_zero(U32.and(bits,0))) == True{} : Bool}
  %Equal.sym(U32,U32.and(bits,0),0,cleared(bits)) : {U32.is_zero(_) == True{} : Bool}
  {==}

def position_mask(filled: Bool, bit: U32) -> Count.Fixed:
  match filled:
    case False{}: Count.Fixed{0,bit}
    case True{}: Count.Fixed{bit,0}


def absent(+bits: U32,+row: Nat, within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {U32.is_zero(U32.and(bits,U32.shln(1,row))) == Bool.not(Cells.cell(bits,row)) : Bool}:
  match bits:
    case U32{+word}:
      %Equal.sym(U32,U32.shln(1,row),U32{marker(32n,row)},shift_marker(row)) :
        {U32.is_zero(U32.and(bits,_)) == Bool.not(Cells.cell(bits,row)) : Bool}
      row_compare(32n,word,row,False{},within)

def position(+bits: U32, +row: Nat, +filled: Bool, within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {Laws.fits(bits,position_mask(filled,U32.shln(1,row))) == Laws.agrees(filled,Cells.cell(bits,row)) : Bool}:
  match bits filled:
    case U32{+word} False{}:
      %Equal.sym(U32,U32.and(bits,0),0,cleared(bits)) :
        {Bool.and(U32.is_eq(_,0),U32.is_zero(U32.and(bits,U32.shln(1,row)))) ==
          Laws.agrees(False{},Cells.cell(bits,row)) : Bool}
      absent(bits,row,within)
    case U32{+word} True{}:
      %Equal.sym(U32,U32.shln(1,row),U32{marker(32n,row)},shift_marker(row)) :
        {Upper.matches(bits,_,0) == Laws.agrees(True{},Cells.cell(bits,row)) : Bool}
      %Equal.sym(U32,U32.and(bits,0),0,cleared(bits)) :
        {Bool.and(U32.is_eq(U32.and(bits,U32{marker(32n,row)}),U32{marker(32n,row)}),U32.is_zero(_)) ==
          Laws.agrees(True{},Cells.cell(bits,row)) : Bool}
      +check = U32.is_eq(U32.and(bits,U32{marker(32n,row)}),U32{marker(32n,row)})
      Equal.trans(Bool,Bool.and(check,True{}),check,Laws.agrees(True{},Cells.cell(bits,row)),
        and_true(check),row_compare(32n,word,row,True{},within))

def or_word_zero(+n: Nat,+w: Word(n)) -> {Word.or(n,w,Word.zero(n)) == w : Word(n)}:
  match n w:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},+tail}:
      WordEq.cons(k,False{},Word.or(k,tail,Word.zero(k)),tail,or_word_zero(k,tail))
    case 1n+k WCon{True{},+tail}:
      WordEq.cons(k,True{},Word.or(k,tail,Word.zero(k)),tail,or_word_zero(k,tail))

def or_zero(+bits: U32) -> {U32.or(bits,0) == bits : U32}:
  match bits:
    case U32{+w}: WordEq.u32(Word.or(32n,w,Word.zero(32n)),w,or_word_zero(32n,w))


def fix_true(+bits: U32, +ones: U32, +zeros: U32, +bit: U32) ->
  {Upper.matches(bits,U32.or(ones,bit),zeros) ==
    Bool.and(Upper.matches(bits,ones,zeros),Upper.matches(bits,bit,0)) : Bool}:
  %or_zero(zeros) : {Upper.matches(bits,U32.or(ones,bit),_) ==
    Bool.and(Upper.matches(bits,ones,zeros),Upper.matches(bits,bit,0)) : Bool}
  Mask.codec_roof_mask_intersection(bits,ones,zeros,bit,0)

def fix_false(+bits: U32, +ones: U32, +zeros: U32, +bit: U32) ->
  {Upper.matches(bits,ones,U32.or(zeros,bit)) ==
    Bool.and(Upper.matches(bits,ones,zeros),Upper.matches(bits,0,bit)) : Bool}:
  %or_zero(ones) : {Upper.matches(bits,_,U32.or(zeros,bit)) ==
    Bool.and(Upper.matches(bits,ones,zeros),Upper.matches(bits,0,bit)) : Bool}
  Mask.codec_roof_mask_intersection(bits,ones,zeros,0,bit)

def update(+bits: U32, +filled: Bool, +bit: U32, +given: Upper.Masked) ->
  {Laws.captured(bits,Upper.set_bit(filled,bit,given)) ==
    Bool.and(Laws.captured(bits,given),Laws.fits(bits,position_mask(filled,bit))) : Bool}:
  match filled given:
    case True{} Upper.Masked{Count.Fixed{a,b},_}: fix_true(bits,a,b,bit)
    case False{} Upper.Masked{Count.Fixed{a,b},_}: fix_false(bits,a,b,bit)

def observed_head(+bits: U32,+row: Nat,+filled: Bool,+given: Upper.Masked,+tail: Bool,
  within: {Nat.is_lt(row,32n) == True{} : Bool},
  exact: {Laws.captured(bits,given) == tail : Bool}) ->
  {Laws.captured(bits,Upper.set_bit(filled,U32.shln(1,row),given)) ==
    Bool.and(Laws.agrees(filled,Cells.cell(bits,row)),tail) : Bool}:
  +fix = Laws.fits(bits,position_mask(filled,U32.shln(1,row)))
  +orig = Laws.captured(bits,given)
  +observed = Laws.agrees(filled,Cells.cell(bits,row))
  Equal.trans(Bool,Laws.captured(bits,Upper.set_bit(filled,U32.shln(1,row),given)),Bool.and(orig,fix),Bool.and(observed,tail),
    update(bits,filled,U32.shln(1,row),given),
    Equal.trans(Bool,Bool.and(orig,fix),Bool.and(tail,observed),Bool.and(observed,tail),
      Union.and_eq(orig,fix,tail,observed,exact,position(bits,row,filled,within)),and_comm(tail,observed)))

def Laws.codec_roof_prefix_column_exact(rows,prefix,bits,within):
  match rows prefix:
    case 0n _: wildcard(bits)
    case 1n+k Nil{}: wildcard(bits)
    case 1n++k Con{head,+tail}:
      +lt = A.le_lt(k,31n,within)
      observed_head(bits,k,head,Upper.take(k,tail),Laws.column(k,bits,tail),lt,
        Laws.codec_roof_prefix_column_exact(k,tail,bits,A.le_step(k,31n,within)))

def same_rest(filled: Bool, bit: U32, +given: Upper.Masked) ->
  {Laws.rest(Upper.set_bit(filled,bit,given)) == Laws.rest(given) : +List<Bool>}:
  match filled given:
    case False{} Upper.Masked{Count.Fixed{a,b},tail}: {==}
    case True{} Upper.Masked{Count.Fixed{a,b},tail}: {==}

def Laws.codec_roof_prefix_split_rest(rows,prefix):
  match rows prefix:
    case 0n Nil{}: {==}
    case 0n Con{_,_}: {==}
    case 1n+k Nil{}: {==}
    case 1n++k Con{head,+tail}:
      Equal.trans(+List<Bool>,Laws.rest(Upper.set_bit(head,U32.shln(1,k),Upper.take(k,tail))),Laws.rest(Upper.take(k,tail)),
        List.drop(&2,Bool,tail,k),same_rest(head,U32.shln(1,k),Upper.take(k,tail)),Laws.codec_roof_prefix_split_rest(k,tail))

def next_column(+n: Nat,+bits: U32,+board: +List<U32>,+given: Upper.Masked) ->
  {Laws.matches_board(Con{bits,board},Upper.append_mask(given,rest => Upper.masks(n,rest))) ==
    Bool.and(Laws.captured(bits,given),Laws.matches_board(board,Upper.masks(n,Laws.rest(given)))) : Bool}:
  match given:
    case Upper.Masked{_,_}: {==}

def empty_board(+n: Nat,given: Upper.Masked) ->
  {Laws.matches_board([],Upper.append_mask(given,rest => Upper.masks(n,rest))) == False{} : Bool}:
  match given:
    case Upper.Masked{_,_}: {==}

def Laws.codec_roof_prefix_board_exact(count,prefix,board):
  match count board:
    case 0n Nil{}: {==}
    case 0n Con{_,_}: {==}
    case 1n+k Nil{}: empty_board(k,Upper.take(20n,prefix))
    case 1n+k Con{+bits,+tail}:
      +given = Upper.take(20n,prefix)
      +drop = List.drop(&2,Bool,prefix,20n)
      +head = Laws.captured(bits,given)
      +behind = Laws.matches_board(tail,Upper.masks(k,Laws.rest(given)))
      +front = Laws.column(20n,bits,prefix)
      +rest = Laws.observed(k,drop,tail)
      +advance = Equal.cong(+List<Bool>,Bool,p => Laws.matches_board(tail,Upper.masks(k,p)),
        Laws.rest(given),drop,Laws.codec_roof_prefix_split_rest(20n,prefix))
      Equal.trans(Bool,Laws.matches_board(board,Upper.masks(count,prefix)),Bool.and(head,behind),Bool.and(front,rest),
        next_column(k,bits,tail,given),Union.and_eq(head,behind,front,rest,
          Laws.codec_roof_prefix_column_exact(20n,prefix,bits,{==}),
          Equal.trans(Bool,behind,Laws.matches_board(tail,Upper.masks(k,drop)),rest,advance,Laws.codec_roof_prefix_board_exact(k,drop,tail))))


def same_byte(ok: Bool, +bits: U32, +tail: +List<Upper.Byte>) ->
  {List.filter.put(Upper.Byte,Upper.Byte{bits,Nat.sub(Game.height(bits),U32.popcount(bits)),U32.popcount(bits)},tail,ok) ==
    Upper.keep_byte(ok,bits,tail) : +List<Upper.Byte>}:
  match ok:
    case True{}: {==}
    case False{}: {==}

def refine_head(prior: Bool, +bits: U32, +required: U32, +forbidden: U32, +tail: +List<Upper.Byte>) ->
  {Laws.refine(required,forbidden,Upper.keep_byte(prior,bits,tail)) ==
    Upper.keep_byte(Bool.and(prior,Upper.matches(bits,required,forbidden)),bits,Laws.refine(required,forbidden,tail)) : +List<Upper.Byte>}:
  match prior:
    case False{}: {==}
    case True{}: same_byte(Upper.matches(bits,required,forbidden),bits,Laws.refine(required,forbidden,tail))

def Laws.codec_roof_prefix_options_refined(left,yes,no,required,forbidden):
  match left:
    case 0n: {==}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +prior = Upper.matches(bits,yes,no)
      +extra = Upper.matches(bits,required,forbidden)
      +tail = Upper.options(k,yes,no)
      +tighter = Upper.matches(bits,U32.or(required,yes),U32.or(forbidden,no))
      +check = Equal.trans(Bool,tighter,Bool.and(extra,prior),Bool.and(prior,extra),
        Mask.codec_roof_mask_intersection(bits,required,forbidden,yes,no),and_comm(extra,prior))
      %Equal.sym(Bool,tighter,Bool.and(prior,extra),check) :
        {Upper.keep_byte(_,bits,Upper.options(k,U32.or(required,yes),U32.or(forbidden,no))) ==
          Laws.refine(required,forbidden,Upper.keep_byte(prior,bits,tail)) : +List<Upper.Byte>}
      %Equal.sym(+List<Upper.Byte>,Upper.options(k,U32.or(required,yes),U32.or(forbidden,no)),Laws.refine(required,forbidden,tail),
        Laws.codec_roof_prefix_options_refined(k,yes,no,required,forbidden)) :
        {Upper.keep_byte(Bool.and(prior,extra),bits,_) ==
          Laws.refine(required,forbidden,Upper.keep_byte(prior,bits,tail)) : +List<Upper.Byte>}
      Equal.sym(+List<Upper.Byte>,Laws.refine(required,forbidden,Upper.keep_byte(prior,bits,tail)),
        Upper.keep_byte(Bool.and(prior,extra),bits,Laws.refine(required,forbidden,tail)),
        refine_head(prior,bits,required,forbidden,tail))

def Laws.codec_roof_prefix_row_schedule_refined(fixed,required,forbidden):
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{+ones,+zeros},+rest}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      +tail = Bound.columns(rest,required,forbidden)
      +next = Laws.refine_board(required,forbidden,Upper.columns(rest))
      +first = Upper.options(240n,U32.or(required,yes),U32.or(forbidden,no))
      +second = Laws.refine(required,forbidden,Upper.options(240n,yes,no))
      Equal.trans(+List<+List<Upper.Byte>>,Con{first,tail},Con{second,tail},Con{second,next},
        Equal.cong(+List<Upper.Byte>,+List<+List<Upper.Byte>>,head => Con{head,tail},first,second,
          Laws.codec_roof_prefix_options_refined(240n,yes,no,required,forbidden)),
        Equal.cong(+List<+List<Upper.Byte>>,+List<+List<Upper.Byte>>,suffix => Con{second,suffix},tail,next,
          Laws.codec_roof_prefix_row_schedule_refined(rest,required,forbidden)))

def compatible(+bit: Bool,+yes: Bool,no: Bool) -> Bool:
  Bool.and(Laws.agrees(yes,Bool.and(bit,yes)),Bool.not(Bool.and(bit,no)))

def matches_word(+n: Nat,+bits: Word(n),+yes: Word(n),+no: Word(n)) -> Bool:
  Bool.and(Cmp.is_eq(Word.cmp(n,Word.and(n,bits,yes),yes)),
    Cmp.is_eq(Word.cmp(n,Word.and(n,bits,no),Word.zero(n))))

def observations(n: Nat, bits: Word(n), yes: Word(n), no: Word(n)) -> Bool:
  match n bits yes no:
    case 0n WNil{} WNil{} WNil{}: True{}
    case 1n+k WCon{a,b} WCon{c,d} WCon{e,f}: Bool.and(compatible(a,c,e),observations(k,b,d,f))

def compare_cell(+a: Bool,+b: Bool,+tail: Cmp) ->
  {Cmp.is_eq(Word.cmp.fin(a,b,tail)) == Bool.and(Laws.agrees(b,a),Cmp.is_eq(tail)) : Bool}:
  match a b:
    case False{} False{}: Eq.cmp_equal_heads(False{},tail)
    case True{} True{}: Eq.cmp_equal_heads(True{},tail)
    case False{} True{}: Eq.cmp_different_heads(False{},tail)
    case True{} False{}: Eq.cmp_different_heads(True{},tail)

def combine_tests(+bit: Bool,+yes: Bool,+no: Bool,+need: Cmp,+absent: Cmp) ->
  {Bool.and(Cmp.is_eq(Word.cmp.fin(Bool.and(bit,yes),yes,need)),
    Cmp.is_eq(Word.cmp.fin(Bool.and(bit,no),False{},absent))) ==
    Bool.and(compatible(bit,yes,no),Bool.and(Cmp.is_eq(need),Cmp.is_eq(absent))) : Bool}:
  +need_bit = Bool.and(bit,yes)
  +absent_bit = Bool.and(bit,no)
  +a = Laws.agrees(yes,need_bit)
  +b = Cmp.is_eq(need)
  +c = Bool.not(absent_bit)
  +d = Cmp.is_eq(absent)
  Equal.trans(Bool,
    Bool.and(Cmp.is_eq(Word.cmp.fin(need_bit,yes,need)),Cmp.is_eq(Word.cmp.fin(absent_bit,False{},absent))),
    Bool.and(Bool.and(a,b),Bool.and(c,d)),Bool.and(Bool.and(a,c),Bool.and(b,d)),
    Union.and_eq(Cmp.is_eq(Word.cmp.fin(need_bit,yes,need)),Cmp.is_eq(Word.cmp.fin(absent_bit,False{},absent)),
      Bool.and(a,b),Bool.and(c,d),compare_cell(need_bit,yes,need),compare_cell(absent_bit,False{},absent)),
    Union.exchange_checks(a,b,c,d))

def observations_match(+n: Nat,+bits: Word(n),+yes: Word(n),+no: Word(n)) ->
  {matches_word(n,bits,yes,no) == observations(n,bits,yes,no) : Bool}:
  match n bits yes no:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n+k WCon{+a,+b} WCon{+c,+d} WCon{+e,+f}:
      +head = compatible(a,c,e)
      Equal.trans(Bool,matches_word(n,bits,yes,no),Bool.and(head,matches_word(k,b,d,f)),observations(n,bits,yes,no),
        combine_tests(a,c,e,Word.cmp(k,Word.and(k,b,d),d),Word.cmp(k,Word.and(k,b,f),Word.zero(k))),
        Equal.cong(Bool,Bool,x => Bool.and(head,x),matches_word(k,b,d,f),observations(k,b,d,f),observations_match(k,b,d,f)))

def pad_observations(+n: Nat,+bits: Word(n),+yes: Word(n),+no: Word(n)) ->
  {observations(1n+n,Word.shr.pad(n,bits),Word.shr.pad(n,yes),Word.shr.pad(n,no)) ==
    observations(n,bits,yes,no) : Bool}:
  match n bits yes no:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n+k WCon{a,+b} WCon{c,+d} WCon{e,+f}:
      Equal.cong(Bool,Bool,x => Bool.and(compatible(a,c,e),x),
        observations(1n+k,Word.shr.pad(k,b),Word.shr.pad(k,d),Word.shr.pad(k,f)),
        observations(k,b,d,f),pad_observations(k,b,d,f))

def shifted_observations(+bits: Word(31n),+yes: Word(31n),+no: Word(31n)) ->
  {Upper.matches(U32{Word.shr.pad(31n,bits)},U32{Word.shr.pad(31n,yes)},U32{Word.shr.pad(31n,no)}) ==
    observations(31n,bits,yes,no) : Bool}:
  +b = Word.shr.pad(31n,bits)
  +y = Word.shr.pad(31n,yes)
  +z = Word.shr.pad(31n,no)
  Equal.trans(Bool,matches_word(32n,b,y,z),observations(32n,b,y,z),observations(31n,bits,yes,no),
    observations_match(32n,b,y,z),pad_observations(31n,bits,yes,no))

def mask_lowest(+bits: U32,+yes: U32,+no: U32) ->
  {Upper.matches(bits,yes,no) ==
    Bool.and(Laws.cell_fits(bits,yes,no,0n),Upper.matches(U32.shr(bits),U32.shr(yes),U32.shr(no))) : Bool}:
  match bits yes no:
    case U32{WCon{+a,+b}} U32{WCon{+c,+d}} U32{WCon{+e,+f}}:
      +head = compatible(a,c,e)
      +tail = Upper.matches(U32.shr(bits),U32.shr(yes),U32.shr(no))
      +observed = observations(31n,b,d,f)
      Equal.trans(Bool,Upper.matches(bits,yes,no),Bool.and(head,observed),Bool.and(head,tail),
        observations_match(32n,WCon{a,b},WCon{c,d},WCon{e,f}),
        Equal.cong(Bool,Bool,x => Bool.and(head,x),observed,tail,
          Equal.sym(Bool,tail,observed,shifted_observations(b,d,f))))

def shifted_cell_end(+bits: U32,+yes: U32,+no: U32,+row: Nat) ->
  {compatible(Cells.cell(bits,row),Cells.cell(yes,row),Cells.cell(U32.shrn(no,row),0n)) == Laws.cell_fits(bits,yes,no,row) : Bool}:
  Equal.cong(Bool,Bool,x => compatible(Cells.cell(bits,row),Cells.cell(yes,row),x),
    Cells.cell(U32.shrn(no,row),0n),Cells.cell(no,row),Index.shrn_cell_index(no,row,0n))

def shifted_cell(+bits: U32,+yes: U32,+no: U32,+row: Nat) ->
  {Laws.cell_fits(U32.shrn(bits,row),U32.shrn(yes,row),U32.shrn(no,row),0n) == Laws.cell_fits(bits,yes,no,row) : Bool}:
  %Equal.sym(Bool,Cells.cell(U32.shrn(bits,row),0n),Cells.cell(bits,row),Index.shrn_cell_index(bits,row,0n)) :
    {compatible(_,Cells.cell(U32.shrn(yes,row),0n),Cells.cell(U32.shrn(no,row),0n)) == Laws.cell_fits(bits,yes,no,row) : Bool}
  %Equal.sym(Bool,Cells.cell(U32.shrn(yes,row),0n),Cells.cell(yes,row),Index.shrn_cell_index(yes,row,0n)) :
    {compatible(Cells.cell(bits,row),_,Cells.cell(U32.shrn(no,row),0n)) == Laws.cell_fits(bits,yes,no,row) : Bool}
  shifted_cell_end(bits,yes,no,row)

def and_assoc(a: Bool,b: Bool,c: Bool) -> {Bool.and(a,Bool.and(b,c)) == Bool.and(Bool.and(a,b),c) : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def Laws.codec_roof_prefix_mask_bands(rows,bits,required,forbidden):
  match rows:
    case 0n: {==}
    case 1n++k:
      +low = Laws.low_rows(k,bits,required,forbidden)
      +head = Laws.cell_fits(bits,required,forbidden,k)
      +b = U32.shrn(bits,k)
      +y = U32.shrn(required,k)
      +z = U32.shrn(forbidden,k)
      +remaining = Upper.matches(b,y,z)
      +upper = Upper.matches(U32.shr(b),U32.shr(y),U32.shr(z))
      +first = Laws.cell_fits(b,y,z,0n)
      Equal.trans(Bool,Upper.matches(bits,required,forbidden),Bool.and(low,remaining),Bool.and(Bool.and(low,head),upper),
        Laws.codec_roof_prefix_mask_bands(k,bits,required,forbidden),
        Equal.trans(Bool,Bool.and(low,remaining),Bool.and(low,Bool.and(head,upper)),Bool.and(Bool.and(low,head),upper),
          Equal.cong(Bool,Bool,x => Bool.and(low,x),remaining,Bool.and(head,upper),
            Equal.trans(Bool,remaining,Bool.and(first,upper),Bool.and(head,upper),mask_lowest(b,y,z),
              Equal.cong(Bool,Bool,x => Bool.and(x,upper),first,head,shifted_cell(bits,required,forbidden,k)))),
          and_assoc(low,head,upper)))

def present(+bits: U32,+row: Nat, within: {Nat.is_lt(row,32n) == True{} : Bool}) ->
  {U32.is_ne(U32.and(bits,U32.shln(1,row)),0) == Cells.cell(bits,row) : Bool}:
  +check = U32.is_zero(U32.and(bits,U32.shln(1,row)))
  +value = Cells.cell(bits,row)
  Equal.trans(Bool,Bool.not(check),Bool.not(Bool.not(value)),value,
    Equal.cong(Bool,Bool,Bool.not,check,Bool.not(value),absent(bits,row,within)),
    Equal.sym(Bool,value,Bool.not(Bool.not(value)),Union.double_not(value)))

def row_step(yes: Bool,no: Bool,+filled: Nat,+free: Nat) ->
  {Count.append_row(yes,no,Count.Row{filled,free}) ==
    Count.Row{Nat.add(Bool.pick(Nat,yes,1n,0n),filled),
      Nat.add(Bool.pick(Nat,Bool.not(Bool.or(yes,no)),1n,0n),free)} : Count.Row}:
  match yes no:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def Laws.codec_roof_prefix_row_counts_exact(row,fixed,within):
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{+ones,+zeros},+tail}:
      +bit = U32.shln(1,row)
      +yes = Cells.cell(ones,row)
      +no = Cells.cell(zeros,row)
      +filled = Laws.filled_cells(row,tail)
      +free = Laws.free_cells(row,tail)
      %Equal.sym(Bool,U32.is_ne(U32.and(ones,bit),0),yes,present(ones,row,within)) :
        {Count.append_row(_,U32.is_ne(U32.and(zeros,bit),0),Count.row_at(tail,row)) ==
          Count.Row{Nat.add(Bool.pick(Nat,yes,1n,0n),filled),
            Nat.add(Bool.pick(Nat,Bool.not(Bool.or(yes,no)),1n,0n),free)} : Count.Row}
      %Equal.sym(Bool,U32.is_ne(U32.and(zeros,bit),0),no,present(zeros,row,within)) :
        {Count.append_row(yes,_,Count.row_at(tail,row)) ==
          Count.Row{Nat.add(Bool.pick(Nat,yes,1n,0n),filled),
            Nat.add(Bool.pick(Nat,Bool.not(Bool.or(yes,no)),1n,0n),free)} : Count.Row}
      %Equal.sym(Count.Row,Count.row_at(tail,row),Count.Row{filled,free},
        Laws.codec_roof_prefix_row_counts_exact(row,tail,within)) :
        {Count.append_row(yes,no,_) ==
          Count.Row{Nat.add(Bool.pick(Nat,yes,1n,0n),filled),
            Nat.add(Bool.pick(Nat,Bool.not(Bool.or(yes,no)),1n,0n),free)} : Count.Row}
      row_step(yes,no,filled,free)
