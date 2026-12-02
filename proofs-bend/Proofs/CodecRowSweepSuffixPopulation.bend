import Base
import ../Tetris/CodecPrefix.bend as Join
import ./Arithmetic.bend as A
import ./CodecWordPopulation.bend as WordProof
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRowSweepSuffixPopulationLaws.bend as Laws
import ./WordEquality.bend as WordEq

def Laws.codec_row_sweep_suffix_occurrences(seen,open,tail,top,items,word):
  match seen top:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      +n = Laws.width(k,open,tail)
      +kept = Words.drop_head(n,bit,items)
      +whole = Laws.restore(k,open,tail,rest,word)
      Equal.trans(Nat,Words.copies(Nat.add(open,tail),word,Laws.strip(k,open,tail,rest,kept)),Words.copies(n,whole,kept),
        Words.copies(1n+n,WCon{bit,whole},items),Laws.codec_row_sweep_suffix_occurrences(k,open,tail,rest,kept,word),WordProof.branch_copies(n,bit,whole,items))

def PrefixDrop(+seen: Nat,+open: Nat,+tail: Nat,+top: Word(seen),+bit: Bool,+items: +List<Word(1n+Laws.width(seen,open,tail))>) -> Data:
  +width = Laws.width(seen,open,tail)
  +kept = Words.drop_head(width,bit,items)
  Sigma<&2,&2,{List.length(&2,Word(1n+width),items) == List.length(&2,Word(width),kept) : Nat},_ =>
    Laws.Supported(seen,open,tail,top,kept)>

def keep_head(+seen: Nat,+open: Nat,+tail: Nat,+top: Word(seen),+bit: Bool,
  +head: Word(Laws.width(seen,open,tail)),+items: +List<Word(1n+Laws.width(seen,open,tail))>,
  agrees: {Laws.agrees(seen,open,tail,top,head) == True{} : Bool}, prior: PrefixDrop(seen,open,tail,top,bit,items)) ->
  Sigma<&2,&2,{List.length(&2,Word(1n+Laws.width(seen,open,tail)),Con{WCon{bit,head},items}) ==
    List.length(&2,Word(Laws.width(seen,open,tail)),Con{head,Words.drop_head(Laws.width(seen,open,tail),bit,items)}) : Nat},_ =>
    Laws.Supported(seen,open,tail,top,Con{head,Words.drop_head(Laws.width(seen,open,tail),bit,items)})>:
  (length,proof) = prior
  +width = Laws.width(seen,open,tail)
  (Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(1n+width),items),List.length(&2,Word(width),Words.drop_head(width,bit,items)),length),
    (agrees,proof))

def drop_supported(+seen: Nat,+open: Nat,+tail: Nat,+top: Word(seen),bit: Bool,items: +List<Word(1n+Laws.width(seen,open,tail))>,
  evidence: Laws.Supported(1n+seen,open,tail,WCon{bit,top},items)) ->
  PrefixDrop(seen,open,tail,top,bit,items):
  match bit items:
    case False{} Nil{}: ({==},Unit{})
    case True{} Nil{}: ({==},Unit{})
    case False{} Con{WCon{False{},+head},+next}:
      (agrees,later) = evidence
      keep_head(seen,open,tail,top,False{},head,next,agrees,drop_supported(seen,open,tail,top,False{},next,later))
    case True{} Con{WCon{True{},+head},+next}:
      (agrees,later) = evidence
      keep_head(seen,open,tail,top,True{},head,next,agrees,drop_supported(seen,open,tail,top,True{},next,later))
    case False{} Con{WCon{True{},+head},+next}:
      (wrong,_) = evidence
      Empty.absurd(PrefixDrop(seen,open,tail,top,False{},Con{WCon{True{},head},next}),A.false_true(wrong))
    case True{} Con{WCon{False{},+head},+next}:
      (wrong,_) = evidence
      Empty.absurd(PrefixDrop(seen,open,tail,top,True{},Con{WCon{False{},head},next}),A.false_true(wrong))

def after_drop(+seen: Nat,+open: Nat,+tail: Nat,+top: Word(seen),+bit: Bool,
  +items: +List<Word(1n+Laws.width(seen,open,tail))>,
  receipt: PrefixDrop(seen,open,tail,top,bit,items),
  next: Laws.Supported(seen,open,tail,top,Words.drop_head(Laws.width(seen,open,tail),bit,items)) ->
    {List.length(&2,Word(Laws.width(seen,open,tail)),Words.drop_head(Laws.width(seen,open,tail),bit,items)) ==
      List.length(&2,Word(Nat.add(open,tail)),Laws.strip(seen,open,tail,top,Words.drop_head(Laws.width(seen,open,tail),bit,items))) : Nat}) ->
  {List.length(&2,Word(1n+Laws.width(seen,open,tail)),items) ==
    List.length(&2,Word(Nat.add(open,tail)),Laws.strip(1n+seen,open,tail,WCon{bit,top},items)) : Nat}:
  (length,proof) = receipt
  +width = Laws.width(seen,open,tail)
  +kept = Words.drop_head(width,bit,items)
  Equal.trans(Nat,List.length(&2,Word(1n+width),items),List.length(&2,Word(width),kept),
    List.length(&2,Word(Nat.add(open,tail)),Laws.strip(seen,open,tail,top,kept)),length,next(proof))

def Laws.codec_row_sweep_suffix_length(seen,open,tail,top,items,supported):
  match seen top:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+rest}:
      +width = Laws.width(k,open,tail)
      +kept = Words.drop_head(width,bit,items)
      after_drop(k,open,tail,rest,bit,items,drop_supported(k,open,tail,rest,bit,items,supported),
        proof => Laws.codec_row_sweep_suffix_length(k,open,tail,rest,kept,proof))

def Laws.codec_row_sweep_suffix_restore(seen,open,tail,top,lower,rest):
  match seen top:
    case 0n WNil{}: {==}
    case 1n++k WCon{+bit,+upper}:
      WordEq.cons(Laws.width(k,open,tail),bit,Laws.restore(k,open,tail,upper,Join.join(open,tail,lower,rest)),
        Join.join(Nat.add(k,open),tail,Join.join(k,open,upper,lower),rest),
        Laws.codec_row_sweep_suffix_restore(k,open,tail,upper,lower,rest))
