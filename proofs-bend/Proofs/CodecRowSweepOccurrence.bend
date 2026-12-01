import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecFreeRows.bend as Free
import ../Tetris/CodecResidual.bend as Residual
import ./Arithmetic.bend as A
import ./BoardCodecLaws.bend as Rank
import ./CodecConvolution.bend as Conv
import ./CodecFactorOrder.bend as Factor
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecQuery.bend as Sum
import ./CodecResidual.bend as ResidualProof
import ./CodecRowSweep.bend as BoundsProof
import ./CodecRowWordList.bend as WordProof
import ./CodecRowWordListLaws.bend as Words
import ./CodecRowSweepHistoryLaws.bend as History
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecRowSweepReplay.bend as ReplayProof
import ./CodecRowSweepReplayLaws.bend as Replay
import ./CodecWide.bend as Math
import ./Equality.bend as BoolEq
import ./WordEquality.bend as WordEq
import ./CodecRowSweepOccurrenceLaws.bend as Laws

def counted(+n: Nat,+target: Word(n)) -> Rank.Counted(n,Laws.only(n,target)):
  match n target:
    case 0n WNil{}: {==}
    case 1n+k WCon{False{},tail}: ({==},counted(k,tail),ResidualProof.reject_counted(k))
    case 1n+k WCon{True{},tail}: ({==},ResidualProof.reject_counted(k),counted(k,tail))

def capacity(+n: Nat,+target: Word(n)) -> {Board.count(n,Laws.only(n,target)) == 1n : Nat}:
  match n target:
    case 0n WNil{}: {==}
    case 1n++k WCon{False{},+tail}:
      Sum.sum_exact(Board.count(k,Laws.only(k,tail)),Board.count(k,Residual.rejected(k)),1n,0n,
        capacity(k,tail),BoundsProof.rejected_mass(k))
    case 1n++k WCon{True{},+tail}:
      Sum.sum_exact(Board.count(k,Residual.rejected(k)),Board.count(k,Laws.only(k,tail)),0n,1n,
        BoundsProof.rejected_mass(k),capacity(k,tail))

def own(+n: Nat,+target: Word(n)) ->
  {Finite.sum(~Words.Bits(),~Words.Filter,~Words.score,Words.words(n),Words.Filter{n,Laws.only(n,target)}) == 1n : Nat}:
  +table = Laws.only(n,target)
  Equal.trans(Nat,Finite.sum(~Words.Bits(),~Words.Filter,~Words.score,Words.words(n),Words.Filter{n,table}),Board.count(n,table),1n,
    Words.codec_row_words_counted_sum(n,table,counted(n,target)),capacity(n,target))

def no_cross(+n: Nat,+x: Word(n),+y: Word(n),proof: {Board.accepted(n,Residual.rejected(n),y) == True{} : Bool},
  +head: Bool) -> {WCon{head,x} == WCon{Bool.not(head),y} : Word(1n+n)}:
  Empty.absurd({WCon{head,x} == WCon{Bool.not(head),y} : Word(1n+n)},A.false_true(
    Equal.trans(Bool,False{},Board.accepted(n,Residual.rejected(n),y),True{},
      Equal.sym(Bool,Board.accepted(n,Residual.rejected(n),y),False{},ResidualProof.reject_language(n,y)),proof)))

def word_sound(+n: Nat,+x: Word(n),+y: Word(n),same: {Laws.same_word(n,x,y) == True{} : Bool}) -> {x == y : Word(n)}:
  match n x y:
    case 0n WNil{} WNil{}: {==}
    case 1n+k WCon{False{},a} WCon{False{},b}: WordEq.cons(k,False{},a,b,word_sound(k,a,b,same))
    case 1n+k WCon{True{},a} WCon{True{},b}: WordEq.cons(k,True{},a,b,word_sound(k,a,b,same))
    case 1n+k WCon{False{},a} WCon{True{},b}: no_cross(k,a,b,same,False{})
    case 1n+k WCon{True{},a} WCon{False{},b}: no_cross(k,a,b,same,True{})

def rows_sound(+n: Nat,+x: +List<Word(1n+n)>,+y: +List<Word(1n+n)>,+same: {Laws.same_rows(n,x,y) == True{} : Bool}) ->
  {x == y : +List<Word(1n+n)>}:
  match x y:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: Empty.absurd({x == y : +List<Word(1n+n)>},A.false_true(same))
    case Con{_,_} Nil{}: Empty.absurd({x == y : +List<Word(1n+n)>},A.false_true(same))
    case Con{+a,+p} Con{+b,+q}:
      +same_head = Laws.same_word(1n+n,a,b)
      +same_tail = Laws.same_rows(n,p,q)
      Equal.trans(+List<Word(1n+n)>,Con{a,p},Con{b,p},Con{b,q},
        Equal.cong(Word(1n+n),+List<Word(1n+n)>,w => Con{w,p},a,b,word_sound(1n+n,a,b,BoolEq.and_left(same_head,same_tail,same))),
        Equal.cong(+List<Word(1n+n)>,+List<Word(1n+n)>,xs => Con{b,xs},p,q,
          rows_sound(n,p,q,BoolEq.and_right(same_head,same_tail,same))))

def include_count(+n: Nat,+wanted: +List<Word(1n+n)>,+word: Word(1n+n),+prior: +List<Word(1n+n)>,
  +next: Maybe<&2,History.Partial<n>>,+tail: +List<Trace.Trace<n>>) ->
  {Laws.copies(n,wanted,Trace.include(n,word,prior,next,tail)) ==
    Nat.add(Nat.mul(Laws.success(n,next), Free.flag(Laws.same_rows(n,wanted,Con{word,prior}))),Laws.copies(n,wanted,tail)) : Nat}:
  match next:
    case None{}: {==}
    case Some{_}:
      +hit = Free.flag(Laws.same_rows(n,wanted,Con{word,prior}))
      Equal.cong(Nat,Nat,k => Nat.add(k,Laws.copies(n,wanted,tail)),hit,Nat.add(hit,0n),Equal.sym(Nat,Nat.add(hit,0n),hit,A.add_zero(hit)))

def append_count(+n: Nat,+wanted: +List<Word(1n+n)>,+a: +List<Trace.Trace<n>>,+b: +List<Trace.Trace<n>>) ->
  {Laws.copies(n,wanted,List.append(&2,Trace.Trace<n>,a,b)) ==
    Nat.add(Laws.copies(n,wanted,a),Laws.copies(n,wanted,b)) : Nat}:
  match a:
    case Nil{}: {==}
    case Con{Trace.Trace{+rows,_},+tail}:
      +x = Free.flag(Laws.same_rows(n,wanted,rows))
      +y = Laws.copies(n,wanted,tail)
      +z = Laws.copies(n,wanted,b)
      Equal.trans(Nat,Nat.add(x,Laws.copies(n,wanted,List.append(&2,Trace.Trace<n>,tail,b))),Nat.add(x,Nat.add(y,z)),Nat.add(Nat.add(x,y),z),
        Equal.cong(Nat,Nat,k => Nat.add(x,k),Laws.copies(n,wanted,List.append(&2,Trace.Trace<n>,tail,b)),Nat.add(y,z),
          append_count(n,wanted,tail,b)),Equal.sym(Nat,Nat.add(Nat.add(x,y),z),Nat.add(x,Nat.add(y,z)),A.add_assoc(x,y,z)))

def gate(+zero: Bool,+one: Bool,fill: Bool) -> Bool:
  match fill:
    case False{}: zero
    case True{}: one

def bit_same(a: Bool,b: Bool) -> Bool:
  match a b:
    case False{} False{}: True{}
    case True{} True{}: True{}
    case _ _: False{}

def head_test(+n: Nat,+want_bit: Bool,+fill: Bool,+want: Word(n),+cells: Word(n)) ->
  {Laws.same_word(1n+n,WCon{want_bit,want},WCon{fill,cells}) ==
    Bool.and(bit_same(want_bit,fill),Laws.same_word(n,want,cells)) : Bool}:
  match want_bit fill:
    case False{} False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: ResidualProof.reject_language(n,cells)
    case True{} False{}: ResidualProof.reject_language(n,cells)

def flag_product(a: Bool,b: Bool) ->
  {Free.flag(Bool.and(a,b)) == Nat.mul(Free.flag(a),Free.flag(b)) : Nat}:
  match a b:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def as_size(flag: Bool) -> {Free.flag(flag) == Board.size(flag) : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def row_weight(+n: Nat,+want: Word(n),raw: Words.Bits()) -> Nat:
  Words.score(Words.Filter{n,Laws.only(n,want)},raw)

def zero_products(+a: Nat,+b: Nat) -> {Nat.mul(a,0n) == Nat.mul(b,0n) : Nat}:
  Equal.trans(Nat,Nat.mul(a,0n),0n,Nat.mul(b,0n),Conv.mul_zero(a),Equal.sym(Nat,Nat.mul(b,0n),0n,Conv.mul_zero(b)))

def branch_weight(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+fill: Bool,+cells: Word(n),+same: Bool,
  receipt: {Laws.same_word(n,want,cells) == same : Bool}) ->
  {Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,cells,fill,r,gate(zero,one,fill))),
      Free.flag(Bool.and(bit_same(want_bit,fill),same))) ==
    Nat.mul(Bool.pick(Nat,bit_same(want_bit,fill),
      Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),0n),Free.flag(same)) : Nat}:
  match want_bit fill same:
    case False{} True{} _: Conv.mul_zero(Laws.success(n,History.place(n,cap,mod,partial,cells,True{},r,one)))
    case True{} False{} _: Conv.mul_zero(Laws.success(n,History.place(n,cap,mod,partial,cells,False{},r,zero)))
    case False{} False{} False{}: zero_products(Laws.success(n,History.place(n,cap,mod,partial,cells,False{},r,zero)),
      Laws.success(n,History.place(n,cap,mod,partial,want,False{},r,zero)))
    case True{} True{} False{}: zero_products(Laws.success(n,History.place(n,cap,mod,partial,cells,True{},r,one)),
      Laws.success(n,History.place(n,cap,mod,partial,want,True{},r,one)))
    case False{} False{} True{}:
      Equal.cong(Word(n),Nat,w => Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,w,False{},r,zero)),1n),
        cells,want,Equal.sym(Word(n),want,cells,word_sound(n,want,cells,receipt)))
    case True{} True{} True{}:
      Equal.cong(Word(n),Nat,w => Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,w,True{},r,one)),1n),
        cells,want,Equal.sym(Word(n),want,cells,word_sound(n,want,cells,receipt)))

def actual_hit(+n: Nat,+want_bit: Bool,+want: Word(n),+wanted: +List<Word(1n+n)>,
  +fill: Bool,+cells: Word(n),+prior: +List<Word(1n+n)>) ->
  {Free.flag(Laws.same_rows(n,Con{WCon{want_bit,want},wanted},Con{WCon{fill,cells},prior})) ==
    Nat.mul(Free.flag(Bool.and(bit_same(want_bit,fill),Laws.same_word(n,want,cells))),Free.flag(Laws.same_rows(n,wanted,prior))) : Nat}:
  +tail = Laws.same_rows(n,wanted,prior)
  +word = Laws.same_word(1n+n,WCon{want_bit,want},WCon{fill,cells})
  +bits = Bool.and(bit_same(want_bit,fill),Laws.same_word(n,want,cells))
  Equal.trans(Nat,Free.flag(Bool.and(word,tail)),Free.flag(Bool.and(bits,tail)),Nat.mul(Free.flag(bits),Free.flag(tail)),
    Equal.cong(Bool,Nat,b => Free.flag(Bool.and(b,tail)),word,bits,head_test(n,want_bit,fill,want,cells)),flag_product(bits,tail))

def gate_weight(+n: Nat,+cap: Nat,+mod: Nat,+row: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+fill: Bool,+raw: Words.Bits(),+tail_hit: Nat) ->
  {Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,Words.read(n,raw),fill,row,gate(zero,one,fill))),
      Nat.mul(Free.flag(Bool.and(bit_same(want_bit,fill),Laws.same_word(n,want,Words.read(n,raw)))),tail_hit)) ==
    Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(want_bit,fill),
      Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,row,gate(zero,one,want_bit))),0n),row_weight(n,want,raw)),tail_hit) : Nat}:
  +cells = Words.read(n,raw)
  +same = Laws.same_word(n,want,cells)
  +hit = Bool.and(bit_same(want_bit,fill),same)
  +mass = Laws.success(n,History.place(n,cap,mod,partial,cells,fill,row,gate(zero,one,fill)))
  +selected = Bool.pick(Nat,bit_same(want_bit,fill),
    Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,row,gate(zero,one,want_bit))),0n)
  +intermediate = Nat.mul(Nat.mul(mass,Free.flag(hit)),tail_hit)
  +expected = Nat.mul(Nat.mul(selected,row_weight(n,want,raw)),tail_hit)
  +test = Nat.mul(selected,Free.flag(same))
  Equal.trans(Nat,Nat.mul(mass,Nat.mul(Free.flag(hit),tail_hit)),intermediate,expected,
    Equal.sym(Nat,intermediate,Nat.mul(mass,Nat.mul(Free.flag(hit),tail_hit)),Math.mul_assoc(mass,Free.flag(hit),tail_hit)),
    Equal.cong(Nat,Nat,w => Nat.mul(w,tail_hit),Nat.mul(mass,Free.flag(hit)),Nat.mul(selected,row_weight(n,want,raw)),
      Equal.trans(Nat,Nat.mul(mass,Free.flag(hit)),test,Nat.mul(selected,row_weight(n,want,raw)),
        branch_weight(n,cap,mod,row,zero,one,partial,want_bit,want,fill,cells,same,{==}),
        Equal.cong(Nat,Nat,w => Nat.mul(selected,w),Free.flag(same),row_weight(n,want,raw),as_size(same)))))

def branch_count(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+wanted: +List<Word(1n+n)>,+fill: Bool,+raw: Words.Bits(),+prior: +List<Word(1n+n)>,
  +tail: +List<Trace.Trace<n>>) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},
      Trace.include(n,WCon{fill,Words.read(n,raw)},prior,History.place(n,cap,mod,partial,Words.read(n,raw),fill,r,gate(zero,one,fill)),tail)) ==
    Nat.add(Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(want_bit,fill),
      Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),0n),row_weight(n,want,raw)),
      Free.flag(Laws.same_rows(n,wanted,prior))),Laws.copies(n,Con{WCon{want_bit,want},wanted},tail)) : Nat}:
  +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
  +cells = Words.read(n,raw)
  +word : Word(1n+n) = WCon{fill,cells}
  +next = History.place(n,cap,mod,partial,cells,fill,r,gate(zero,one,fill))
  +old = Laws.copies(n,needle,tail)
  +found = Free.flag(Laws.same_rows(n,needle,Con{word,prior}))
  +suffix_hit = Free.flag(Laws.same_rows(n,wanted,prior))
  +bits = Free.flag(Bool.and(bit_same(want_bit,fill),Laws.same_word(n,want,cells)))
  +pay = Laws.success(n,next)
  +selected = Bool.pick(Nat,bit_same(want_bit,fill),
    Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),0n)
  +expected = Nat.mul(Nat.mul(selected,row_weight(n,want,raw)),suffix_hit)
  Equal.trans(Nat,Laws.copies(n,needle,Trace.include(n,word,prior,next,tail)),Nat.add(Nat.mul(pay,found),old),Nat.add(expected,old),
    include_count(n,needle,word,prior,next,tail),
    Equal.cong(Nat,Nat,w => Nat.add(w,old),Nat.mul(pay,found),expected,
      Equal.trans(Nat,Nat.mul(pay,found),Nat.mul(pay,Nat.mul(bits,suffix_hit)),expected,
        Equal.cong(Nat,Nat,k => Nat.mul(pay,k),found,Nat.mul(bits,suffix_hit),actual_hit(n,want_bit,want,wanted,fill,cells,prior)),
        gate_weight(n,cap,mod,r,zero,one,partial,want_bit,want,fill,raw,suffix_hit))))

def split_count(bit: Bool,+payment: Nat,+row: Nat,+prior: Nat,+tail: Nat) ->
  {Nat.add(Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(bit,False{}),payment,0n),row),prior),
    Nat.add(Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(bit,True{}),payment,0n),row),prior),tail)) ==
    Nat.add(Nat.mul(Nat.mul(payment,row),prior),tail) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def both(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,zero: Bool,one: Bool,+partial: History.Partial<n>,
  +prior: +List<Word(1n+n)>,raw: Words.Bits(),later: +List<Trace.Trace<n>>) -> +List<Trace.Trace<n>>:
  +cells = Words.read(n,raw)
  Trace.include(n,WCon{False{},cells},prior,History.place(n,cap,mod,partial,cells,False{},r,zero),
    Trace.include(n,WCon{True{},cells},prior,History.place(n,cap,mod,partial,cells,True{},r,one),later))

def both_counts(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+wanted: +List<Word(1n+n)>,+prior: +List<Word(1n+n)>,+raw: Words.Bits(),+later: +List<Trace.Trace<n>>) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},both(n,cap,mod,r,zero,one,partial,prior,raw,later)) ==
    Nat.add(Nat.mul(Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),
      row_weight(n,want,raw)),Free.flag(Laws.same_rows(n,wanted,prior))),Laws.copies(n,Con{WCon{want_bit,want},wanted},later)) : Nat}:
  +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
  +cells = Words.read(n,raw)
  +second = Trace.include(n,WCon{True{},cells},prior,History.place(n,cap,mod,partial,cells,True{},r,one),later)
  +before = Laws.copies(n,needle,both(n,cap,mod,r,zero,one,partial,prior,raw,later))
  +actual = Laws.copies(n,needle,second)
  +tail = Laws.copies(n,needle,later)
  +payment = Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit)))
  +scored = row_weight(n,want,raw)
  +matched = Free.flag(Laws.same_rows(n,wanted,prior))
  +a = Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(want_bit,False{}),payment,0n),scored),matched)
  +b = Nat.mul(Nat.mul(Bool.pick(Nat,bit_same(want_bit,True{}),payment,0n),scored),matched)
  +total = Nat.add(Nat.mul(Nat.mul(payment,scored),matched),tail)
  Equal.trans(Nat,before,Nat.add(a,actual),total,branch_count(n,cap,mod,r,zero,one,partial,want_bit,want,wanted,False{},raw,prior,second),
    Equal.trans(Nat,Nat.add(a,actual),Nat.add(a,Nat.add(b,tail)),total,
      Equal.cong(Nat,Nat,w => Nat.add(a,w),actual,Nat.add(b,tail),branch_count(n,cap,mod,r,zero,one,partial,want_bit,want,wanted,True{},raw,prior,later)),
      split_count(want_bit,payment,scored,matched,tail)))


def row_total(+n: Nat,want: Word(n),words: +List<Words.Bits()>) -> Nat:
  Finite.sum(~Words.Bits(),~Words.Filter,~Words.score,words,Words.Filter{n,Laws.only(n,want)})

def extend_exact(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+wanted: +List<Word(1n+n)>,+prior: +List<Word(1n+n)>,+words: +List<Words.Bits()>) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},Trace.extend(n,cap,mod,r,zero,one,prior,partial,words)) ==
    Nat.mul(Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),row_total(n,want,words)),
      Free.flag(Laws.same_rows(n,wanted,prior))) : Nat}:
  match words:
    case Nil{}:
      +p = Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit)))
      +matched = Free.flag(Laws.same_rows(n,wanted,prior))
      Equal.cong(Nat,Nat,x => Nat.mul(x,matched),0n,Nat.mul(p,0n),Equal.sym(Nat,Nat.mul(p,0n),0n,Conv.mul_zero(p)))
    case Con{+raw,+tail}:
      +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
      +later = Trace.extend(n,cap,mod,r,zero,one,prior,partial,tail)
      +rest = Laws.copies(n,needle,later)
      +p = Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit)))
      +hit = Free.flag(Laws.same_rows(n,wanted,prior))
      +a = row_weight(n,want,raw)
      +b = row_total(n,want,tail)
      +x = Nat.mul(Nat.mul(p,a),hit)
      +y = Nat.mul(Nat.mul(p,b),hit)
      +wanted_total = Nat.mul(Nat.mul(p,Nat.add(a,b)),hit)
      Equal.trans(Nat,Laws.copies(n,needle,both(n,cap,mod,r,zero,one,partial,prior,raw,later)),Nat.add(x,rest),wanted_total,
        both_counts(n,cap,mod,r,zero,one,partial,want_bit,want,wanted,prior,raw,later),
        Equal.trans(Nat,Nat.add(x,rest),Nat.add(x,y),wanted_total,
          Equal.cong(Nat,Nat,k => Nat.add(x,k),rest,y,extend_exact(n,cap,mod,r,zero,one,partial,want_bit,want,wanted,prior,tail)),
          Equal.trans(Nat,Nat.add(x,y),Nat.mul(Nat.add(Nat.mul(p,a),Nat.mul(p,b)),hit),wanted_total,
            Equal.sym(Nat,Nat.mul(Nat.add(Nat.mul(p,a),Nat.mul(p,b)),hit),Nat.add(x,y),Math.mul_left_sum(Nat.mul(p,a),Nat.mul(p,b),hit)),
            Equal.cong(Nat,Nat,k => Nat.mul(k,hit),Nat.add(Nat.mul(p,a),Nat.mul(p,b)),Nat.mul(p,Nat.add(a,b)),
              Equal.sym(Nat,Nat.mul(p,Nat.add(a,b)),Nat.add(Nat.mul(p,a),Nat.mul(p,b)),Math.mul_right_sum(p,a,b))))))

def collapse_cells(+n: Nat,+cap: Nat,+mod: Nat,+r: Free.Row,+zero: Bool,+one: Bool,+partial: History.Partial<n>,
  +want_bit: Bool,+want: Word(n),+wanted: +List<Word(1n+n)>,+prior: +List<Word(1n+n)>) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},Trace.extend(n,cap,mod,r,zero,one,prior,partial,Words.words(n))) ==
    Nat.mul(Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit))),Free.flag(Laws.same_rows(n,wanted,prior))) : Nat}:
  +payment = Laws.success(n,History.place(n,cap,mod,partial,want,want_bit,r,gate(zero,one,want_bit)))
  +hit = Free.flag(Laws.same_rows(n,wanted,prior))
  +count = row_total(n,want,Words.words(n))
  Equal.trans(Nat,Laws.copies(n,Con{WCon{want_bit,want},wanted},Trace.extend(n,cap,mod,r,zero,one,prior,partial,Words.words(n))),
    Nat.mul(Nat.mul(payment,count),hit),Nat.mul(payment,hit),
    extend_exact(n,cap,mod,r,zero,one,partial,want_bit,want,wanted,prior,Words.words(n)),
    Equal.cong(Nat,Nat,k => Nat.mul(k,hit),Nat.mul(payment,count),payment,
      Equal.trans(Nat,Nat.mul(payment,count),Nat.mul(payment,1n),payment,
        Equal.cong(Nat,Nat,k => Nat.mul(payment,k),count,1n,own(n,want)),Factor.mul_one(payment))))

def one_successor(+n: Nat,+context: Trace.Context,+r: Free.Row,+wanted: +List<Word(1n+n)>,+want_bit: Bool,+want: Word(n),
  +prior: +List<Word(1n+n)>,+partial: History.Partial<n>) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},ReplayProof.successors(n,context,r,Trace.Trace{prior,partial})) ==
    Nat.mul(Laws.success(n,Replay.place(n,context,r,want,want_bit,Some{partial})),Free.flag(Laws.same_rows(n,wanted,prior))) : Nat}:
  match context r want_bit:
    case Trace.Context{+cap,+mod,_,_,_,_} Free.Row{+zero,+one,_,_,_} False{}:
      collapse_cells(n,cap,mod,r,zero,one,partial,False{},want,wanted,prior)
    case Trace.Context{+cap,+mod,_,_,_,_} Free.Row{+zero,+one,_,_,_} True{}:
      collapse_cells(n,cap,mod,r,zero,one,partial,True{},want,wanted,prior)


def replayed_weight(+n: Nat,+context: Trace.Context,+at: Nat,+wanted: +List<Word(1n+n)>,+prior: +List<Word(1n+n)>,
  +partial: History.Partial<n>,+want_bit: Bool,+want: Word(n),hit: Bool,
  checked: {Replay.replay(n,context,prior,1n+at) == Some{partial} : Maybe<&2,History.Partial<n>>},
  selected: {Laws.same_rows(n,wanted,prior) == hit : Bool}) ->
  {Nat.mul(Laws.success(n,Replay.place(n,context,Trace.row(context,at),want,want_bit,Some{partial})),Free.flag(hit)) ==
    Nat.mul(Laws.success(n,Replay.replay(n,context,Con{WCon{want_bit,want},wanted},at)),Free.flag(hit)) : Nat}:
  match hit:
    case False{}:
      zero_products(Laws.success(n,Replay.place(n,context,Trace.row(context,at),want,want_bit,Some{partial})),
        Laws.success(n,Replay.replay(n,context,Con{WCon{want_bit,want},wanted},at)))
    case True{}:
      +expected = Replay.replay(n,context,wanted,1n+at)
      +real = Replay.replay(n,context,prior,1n+at)
      +row = Trace.row(context,at)
      +same = Equal.trans(Maybe<&2,History.Partial<n>>,expected,real,Some{partial},
        Equal.cong(+List<Word(1n+n)>,Maybe<&2,History.Partial<n>>,xs => Replay.replay(n,context,xs,1n+at),wanted,prior,
          rows_sound(n,wanted,prior,selected)),checked)
      Equal.cong(Maybe<&2,History.Partial<n>>,Nat,x => Nat.mul(Laws.success(n,Replay.place(n,context,row,want,want_bit,x)),1n),
        Some{partial},expected,Equal.sym(Maybe<&2,History.Partial<n>>,expected,Some{partial},same))

def expected_head(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+wanted: +List<Word(1n+n)>,+want_bit: Bool,
  +want: Word(n),+entry: Trace.Trace<n>,ready: Replay.Valid(n,context,1n+at,depth,entry)) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},ReplayProof.successors(n,context,Trace.row(context,at),entry)) ==
    Nat.mul(Laws.success(n,Replay.replay(n,context,Con{WCon{want_bit,want},wanted},at)),Laws.copies(n,wanted,[entry])) : Nat}:
  match entry:
    case Trace.Trace{+prior,+partial}:
      (checked,_) = ready
      +row = Trace.row(context,at)
      +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
      +hit = Laws.same_rows(n,wanted,prior)
      +marker = Free.flag(hit)
      +actual = Laws.success(n,Replay.place(n,context,row,want,want_bit,Some{partial}))
      +expected = Laws.success(n,Replay.replay(n,context,needle,at))
      Equal.trans(Nat,Laws.copies(n,needle,ReplayProof.successors(n,context,row,entry)),Nat.mul(actual,marker),Nat.mul(expected,Nat.add(marker,0n)),
        one_successor(n,context,row,wanted,want_bit,want,prior,partial),
        Equal.trans(Nat,Nat.mul(actual,marker),Nat.mul(expected,marker),Nat.mul(expected,Nat.add(marker,0n)),
          replayed_weight(n,context,at,wanted,prior,partial,want_bit,want,hit,checked,{==}),
          Equal.cong(Nat,Nat,k => Nat.mul(expected,k),marker,Nat.add(marker,0n),Equal.sym(Nat,Nat.add(marker,0n),marker,A.add_zero(marker)))))

def successor_advance(+n: Nat,+context: Trace.Context,+at: Nat,+entry: Trace.Trace<n>,+tail: +List<Trace.Trace<n>>) ->
  {Trace.advance_at(n,context,at,Con{entry,tail}) ==
    List.append(&2,Trace.Trace<n>,ReplayProof.successors(n,context,Trace.row(context,at),entry),Trace.advance_at(n,context,at,tail)) : +List<Trace.Trace<n>>}:
  match context:
    case Trace.Context{_,_,_,_,_,_}: {==}

def empty_advance(+n: Nat,context: Trace.Context,at: Nat) ->
  {Trace.advance_at(n,context,at,[]) == [] : +List<Trace.Trace<n>>}:
  match context:
    case Trace.Context{_,_,_,_,_,_}: {==}

def combine_head(+n: Nat,+p: Nat,+wanted: +List<Word(1n+n)>,+head: Trace.Trace<n>,+tail: +List<Trace.Trace<n>>) ->
  {Nat.add(Nat.mul(p,Laws.copies(n,wanted,[head])),Nat.mul(p,Laws.copies(n,wanted,tail))) ==
    Nat.mul(p,Laws.copies(n,wanted,Con{head,tail})) : Nat}:
  match head:
    case Trace.Trace{+words,_}:
      +a = Free.flag(Laws.same_rows(n,wanted,words))
      +b = Laws.copies(n,wanted,tail)
      Equal.trans(Nat,Nat.add(Nat.mul(p,Nat.add(a,0n)),Nat.mul(p,b)),Nat.add(Nat.mul(p,a),Nat.mul(p,b)),Nat.mul(p,Nat.add(a,b)),
        Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(p,k),Nat.mul(p,b)),Nat.add(a,0n),a,A.add_zero(a)),
        Equal.sym(Nat,Nat.mul(p,Nat.add(a,b)),Nat.add(Nat.mul(p,a),Nat.mul(p,b)),Math.mul_right_sum(p,a,b)))

def advance_copies(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+wanted: +List<Word(1n+n)>,+want_bit: Bool,
  +want: Word(n),+entries: +List<Trace.Trace<n>>,ready: Replay.Verified(n,context,1n+at,depth,entries)) ->
  {Laws.copies(n,Con{WCon{want_bit,want},wanted},Trace.advance_at(n,context,at,entries)) ==
    Nat.mul(Laws.success(n,Replay.replay(n,context,Con{WCon{want_bit,want},wanted},at)),Laws.copies(n,wanted,entries)) : Nat}:
  match entries:
    case Nil{}:
      +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
      +before = Trace.advance_at(n,context,at,[])
      +payment = Laws.success(n,Replay.replay(n,context,needle,at))
      Equal.trans(Nat,Laws.copies(n,needle,before),0n,Nat.mul(payment,0n),
        Equal.cong(+List<Trace.Trace<n>>,Nat,xs => Laws.copies(n,needle,xs),before,[],empty_advance(n,context,at)),
        Equal.sym(Nat,Nat.mul(payment,0n),0n,Conv.mul_zero(payment)))
    case Con{+head,+tail}:
      (first,next) = ready
      +needle : +List<Word(1n+n)> = Con{WCon{want_bit,want},wanted}
      +before = Trace.advance_at(n,context,at,entries)
      +a = ReplayProof.successors(n,context,Trace.row(context,at),head)
      +b = Trace.advance_at(n,context,at,tail)
      +joined = List.append(&2,Trace.Trace<n>,a,b)
      +x = Laws.copies(n,needle,a)
      +y = Laws.copies(n,needle,b)
      +p = Laws.success(n,Replay.replay(n,context,needle,at))
      +h = Laws.copies(n,wanted,[head])
      +t = Laws.copies(n,wanted,tail)
      +total = Nat.mul(p,Laws.copies(n,wanted,entries))
      Equal.trans(Nat,Laws.copies(n,needle,before),Laws.copies(n,needle,joined),total,
        Equal.cong(+List<Trace.Trace<n>>,Nat,xs => Laws.copies(n,needle,xs),before,joined,successor_advance(n,context,at,head,tail)),
        Equal.trans(Nat,Laws.copies(n,needle,joined),Nat.add(x,y),total,append_count(n,needle,a,b),
          Equal.trans(Nat,Nat.add(x,y),Nat.add(Nat.mul(p,h),Nat.mul(p,t)),total,
            Sum.sum_exact(x,y,Nat.mul(p,h),Nat.mul(p,t),
              expected_head(n,context,at,depth,wanted,want_bit,want,head,first),advance_copies(n,context,at,depth,wanted,want_bit,want,tail,next)),
            combine_head(n,p,wanted,head,tail))))

def Exact(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+entries: +List<Trace.Trace<n>>) -> Type:
  @+wanted: +List<Word(1n+n)> -> @_: {List.length(&2,Word(1n+n),wanted) == depth : Nat} ->
    {Laws.copies(n,wanted,entries) == Laws.success(n,Replay.replay(n,context,wanted,at)) : Nat}

def previous_success(+n: Nat,+context: Trace.Context,+r: Free.Row,+want: Word(n),+fill: Bool,
  prior: Maybe<&2,History.Partial<n>>) ->
  {Nat.mul(Laws.success(n,Replay.place(n,context,r,want,fill,prior)),Laws.success(n,prior)) ==
    Laws.success(n,Replay.place(n,context,r,want,fill,prior)) : Nat}:
  match context prior:
    case _ None{}: {==}
    case Trace.Context{_,_,_,_,_,_} Some{_}: Factor.mul_one(Laws.success(n,Replay.place(n,context,r,want,fill,prior)))

def predecessor(n: Nat) -> Nat:
  match n:
    case 0n: 0n
    case 1n+k: k

def next_exact(+n: Nat,+context: Trace.Context,+at: Nat,+depth: Nat,+entries: +List<Trace.Trace<n>>,
  verified: Replay.Verified(n,context,1n+at,depth,entries),known: Exact(n,context,1n+at,depth,entries),
  +wanted: +List<Word(1n+n)>,sized: {List.length(&2,Word(1n+n),wanted) == 1n+depth : Nat}) ->
  {Laws.copies(n,wanted,Trace.advance_at(n,context,at,entries)) == Laws.success(n,Replay.replay(n,context,wanted,at)) : Nat}:
  match wanted:
    case Nil{}:
      Empty.absurd({Laws.copies(n,[],Trace.advance_at(n,context,at,entries)) == Laws.success(n,Replay.replay(n,context,[],at)) : Nat},
        Factor.impossible_zero(depth,sized))
    case Con{WCon{+fill,+cells},+prior}:
      +expected = Laws.success(n,Replay.replay(n,context,wanted,at))
      +before = Replay.replay(n,context,prior,1n+at)
      +shorter = Equal.cong(Nat,Nat,predecessor,1n+List.length(&2,Word(1n+n),prior),1n+depth,sized)
      Equal.trans(Nat,Laws.copies(n,wanted,Trace.advance_at(n,context,at,entries)),Nat.mul(expected,Laws.copies(n,prior,entries)),expected,
        advance_copies(n,context,at,depth,prior,fill,cells,entries,verified),
        Equal.trans(Nat,Nat.mul(expected,Laws.copies(n,prior,entries)),Nat.mul(expected,Laws.success(n,before)),expected,
          Equal.cong(Nat,Nat,k => Nat.mul(expected,k),Laws.copies(n,prior,entries),Laws.success(n,before),known(prior,shorter)),
          previous_success(n,context,Trace.row(context,at),cells,fill,before)))

def run_exact(+left: Nat,+n: Nat,+context: Trace.Context,+depth: Nat,+entries: +List<Trace.Trace<n>>,
  +verified: Replay.Verified(n,context,left,depth,entries),known: Exact(n,context,left,depth,entries)) ->
  Exact(n,context,0n,Nat.add(depth,left),Trace.run(left,n,context,entries)):
  match left:
    case 0n:
      %Equal.sym(Nat,Nat.add(depth,0n),depth,A.add_zero(depth)) : Exact(n,context,0n,_,entries)
      known
    case 1n++k:
      %Equal.sym(Nat,Nat.add(depth,1n+k),1n+Nat.add(depth,k),A.add_succ(depth,k)) :
        Exact(n,context,0n,_,Trace.run(k,n,context,Trace.advance_at(n,context,k,entries)))
      run_exact(k,n,context,1n+depth,Trace.advance_at(n,context,k,entries),ReplayProof.next_replays(n,context,k,depth,entries,verified),
        +words => sized => next_exact(n,context,k,depth,entries,verified,known,words,sized))

def empty_exact(+n: Nat,+context: Trace.Context,+at: Nat,+wanted: +List<Word(1n+n)>,
  sized: {List.length(&2,Word(1n+n),wanted) == 0n : Nat}) ->
  {Laws.copies(n,wanted,Trace.initial(n)) == Laws.success(n,Replay.replay(n,context,wanted,at)) : Nat}:
  match wanted:
    case Nil{}: {==}
    case Con{_,+tail}:
      +k = List.length(&2,Word(1n+n),tail)
      Empty.absurd({Laws.copies(n,wanted,Trace.initial(n)) == Laws.success(n,Replay.replay(n,context,wanted,at)) : Nat},
        Factor.impossible_zero(k,Equal.sym(Nat,1n+k,0n,sized)))

def Laws.codec_row_sweep_replay_occurrences(n,rows,context,wanted,sized):
  run_exact(rows,n,context,0n,Trace.initial(n),(({==},{==}),Unit{}),+words => length => empty_exact(n,context,rows,words,length))(wanted,sized)
