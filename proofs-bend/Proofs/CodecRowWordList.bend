import Base
import ../Tetris/BoardCodec.bend as Board
import ./BoardCodec.bend as TableProof
import ./Arithmetic.bend as A
import ./WordEquality.bend as WordEq
import ./CodecQuery.bend as Eq
import ./CodecFiniteSum.bend as FiniteProof
import ./CodecFiniteSumLaws.bend as Finite
import ./CodecRowWordListLaws.bend as Laws

def choose(-n: Nat,bit: Bool,zero: Board.Table<n>,one: Board.Table<n>) -> Board.Table<n>:
  match bit:
    case False{}: zero
    case True{}: one

def follows(+n: Nat,bit: Bool,+zero: Board.Table<n>,+one: Board.Table<n>,+bits: Laws.Bits()) ->
  {Laws.score(Laws.Filter{1n+n,Board.fork(n,zero,one)},Con{bit,bits}) ==
    Laws.score(Laws.Filter{n,choose(n,bit,zero,one)},bits) : Nat}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def following(+rows: +List<Laws.Bits()>,+n: Nat,+bit: Bool,+zero: Board.Table<n>,+one: Board.Table<n>) ->
  {Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,Laws.tag(bit,rows),Laws.Filter{1n+n,Board.fork(n,zero,one)}) ==
    Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,rows,Laws.Filter{n,choose(n,bit,zero,one)}) : Nat}:
  match rows:
    case Nil{}: {==}
    case Con{+head,+tail}:
      +parent : Laws.Filter = Laws.Filter{1n+n,Board.fork(n,zero,one)}
      +child : Laws.Filter = Laws.Filter{n,choose(n,bit,zero,one)}
      Eq.sum_exact(Laws.score(parent,Con{bit,head}),Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,Laws.tag(bit,tail),parent),
        Laws.score(child,head),Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,tail,child),
        follows(n,bit,zero,one,head),following(tail,n,bit,zero,one))

def Laws.codec_row_words_counted_sum(n,table,checked):
  match n table:
    case 0n Board.Table{+count,+bit}:
      +mass = Board.size(bit)
      Equal.trans(Nat,Nat.add(mass,0n),mass,count,A.add_zero(mass),Equal.sym(Nat,count,mass,checked))
    case 1n++k Board.Table{+count,Board.Fork{+zero,+one}}:
      (total,z,o) = checked
      +rows = Laws.words(k)
      +left = Laws.tag(False{},rows)
      +right = Laws.tag(True{},rows)
      +root : Laws.Filter = Laws.Filter{1n+k,Board.Table{count,Board.Fork{zero,one}}}
      +fork : Laws.Filter = Laws.Filter{1n+k,Board.fork(k,zero,one)}
      +a = Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,left,fork)
      +b = Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,right,fork)
      +x = Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,rows,Laws.Filter{k,zero})
      +y = Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,rows,Laws.Filter{k,one})
      %Equal.sym(Nat,count,Nat.add(Board.count(k,zero),Board.count(k,one)),total) :
        {Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,Laws.words(1n+k),Laws.Filter{1n+k,Board.Table{_,Board.Fork{zero,one}}}) == _ : Nat}
      Equal.trans(Nat,Finite.sum(~Laws.Bits(),~Laws.Filter,~Laws.score,Laws.words(1n+k),fork),Nat.add(a,b),Nat.add(Board.count(k,zero),Board.count(k,one)),
        Finite.codec_finite_sum_append(~Laws.Bits(),~Laws.Filter,~Laws.score,left,right,fork),
        Equal.trans(Nat,Nat.add(a,b),Nat.add(x,y),Nat.add(Board.count(k,zero),Board.count(k,one)),
          Eq.sum_exact(a,b,x,y,following(rows,k,False{},zero,one),following(rows,k,True{},zero,one)),
          Eq.sum_exact(x,y,Board.count(k,zero),Board.count(k,one),
            Laws.codec_row_words_counted_sum(k,zero,z),Laws.codec_row_words_counted_sum(k,one,o))))

def own_head(+rows: +List<Laws.Bits()>,bit: Bool,+tail: Laws.Bits()) ->
  {Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(bit,rows),Con{bit,tail}) ==
    Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rows,tail) : Nat}:
  match rows bit:
    case Nil{} _: {==}
    case Con{head,rest} False{}:
      Equal.cong(Nat,Nat,n => Nat.add(Laws.same(tail,head),n),Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(False{},rest),Con{False{},tail}),
        Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rest,tail),own_head(rest,False{},tail))
    case Con{head,rest} True{}:
      Equal.cong(Nat,Nat,n => Nat.add(Laws.same(tail,head),n),Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(True{},rest),Con{True{},tail}),
        Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rest,tail),own_head(rest,True{},tail))

def other_head(+rows: +List<Laws.Bits()>,+bit: Bool,+tail: Laws.Bits()) ->
  {Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(Bool.not(bit),rows),Con{bit,tail}) == 0n : Nat}:
  match rows bit:
    case Nil{} _: {==}
    case Con{_,rest} False{}: other_head(rest,False{},tail)
    case Con{_,rest} True{}: other_head(rest,True{},tail)

def copies_in_branches(+rows: +List<Laws.Bits()>,bit: Bool,+needle: Laws.Bits(),
  kept: {Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rows,needle) == 1n : Nat}) ->
  {Nat.add(Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(False{},rows),Con{bit,needle}),
    Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(True{},rows),Con{bit,needle})) == 1n : Nat}:
  match bit:
    case False{}:
      +left = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(False{},rows),Con{False{},needle})
      +right = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(True{},rows),Con{False{},needle})
      +raw = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rows,needle)
      Eq.sum_exact(left,right,1n,0n,Equal.trans(Nat,left,raw,1n,own_head(rows,False{},needle),kept),other_head(rows,False{},needle))
    case True{}:
      +left = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(False{},rows),Con{True{},needle})
      +right = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.tag(True{},rows),Con{True{},needle})
      +raw = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,rows,needle)
      Eq.sum_exact(left,right,0n,1n,other_head(rows,True{},needle),Equal.trans(Nat,right,raw,1n,own_head(rows,True{},needle),kept))

def Laws.codec_row_words_own_occurrence(n,word):
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+tail}:
      +words = Laws.words(k)
      +left = Laws.tag(False{},words)
      +right = Laws.tag(True{},words)
      +needle = Laws.bits(k,tail)
      +prefix : Laws.Bits() = Con{bit,needle}
      +a = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,left,prefix)
      +b = Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,right,prefix)
      Equal.trans(Nat,Finite.sum(~Laws.Bits(),~Laws.Bits(),~Laws.same,Laws.words(1n+k),prefix),Nat.add(a,b),1n,
        Finite.codec_finite_sum_append(~Laws.Bits(),~Laws.Bits(),~Laws.same,left,right,prefix),
        copies_in_branches(words,bit,needle,Laws.codec_row_words_own_occurrence(k,tail)))

def Laws.codec_row_words_read_bits(n,word):
  match n word:
    case 0n WNil{}: {==}
    case 1n++k WCon{bit,+tail}: WordEq.cons(k,bit,Laws.read(k,Laws.bits(k,tail)),tail,Laws.codec_row_words_read_bits(k,tail))
