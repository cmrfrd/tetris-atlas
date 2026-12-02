import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecConvolution.bend as Conv
import ./CodecFreeConvolutionLaws.bend as Lane
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecFreeHistory.bend as HistoryProof
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreeHistoryCopiesLaws.bend as Laws
import ./CodecQuery.bend as Eq
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecRowSweepOccurrence.bend as MatchProof
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowWordListLaws.bend as Words
import ./CodecWide.bend as Wide

def attach_copies(+n: Nat,+wanted: Word(1n+n),+prior: History.Layout(n),+added: Word(1n+n),
  layouts: History.Histories(n),+tail: History.Histories(n)) ->
  {Laws.copies(n,Con{wanted,prior},History.attach(n,added,layouts,tail)) ==
    Nat.add(Nat.mul(Free.flag(Match.same_word(1n+n,wanted,added)),Laws.copies(n,prior,layouts)),Laws.copies(n,Con{wanted,prior},tail)) : Nat}:
  match layouts:
    case Nil{}:
      +carry = Laws.copies(n,Con{wanted,prior},tail)
      +factor = Free.flag(Match.same_word(1n+n,wanted,added))
      Equal.cong(Nat,Nat,x => Nat.add(x,carry),0n,Nat.mul(factor,0n),Equal.sym(Nat,Nat.mul(factor,0n),0n,Conv.mul_zero(factor)))
    case Con{+head,+rest}:
      +needle : History.Layout(n) = Con{wanted,prior}
      +same = Match.same_word(1n+n,wanted,added)
      +head_same = Match.same_rows(n,prior,head)
      +mass = Free.flag(same)
      +a = Free.flag(head_same)
      +b = Laws.copies(n,prior,rest)
      +carry = Laws.copies(n,needle,tail)
      +full = Laws.copies(n,needle,History.attach(n,added,rest,tail))
      +expected = Nat.add(Nat.mul(mass,Nat.add(a,b)),carry)
      Equal.trans(Nat,Nat.add(Free.flag(Bool.and(same,head_same)),full),Nat.add(Nat.mul(mass,a),Nat.add(Nat.mul(mass,b),carry)),expected,
        Eq.sum_exact(Free.flag(Bool.and(same,head_same)),full,Nat.mul(mass,a),Nat.add(Nat.mul(mass,b),carry),
          MatchProof.flag_product(same,head_same),attach_copies(n,wanted,prior,added,rest,tail)),
        Equal.trans(Nat,Nat.add(Nat.mul(mass,a),Nat.add(Nat.mul(mass,b),carry)),Nat.add(Nat.add(Nat.mul(mass,a),Nat.mul(mass,b)),carry),expected,
          Equal.sym(Nat,Nat.add(Nat.add(Nat.mul(mass,a),Nat.mul(mass,b)),carry),Nat.add(Nat.mul(mass,a),Nat.add(Nat.mul(mass,b),carry)),
            A.add_assoc(Nat.mul(mass,a),Nat.mul(mass,b),carry)),
          Equal.cong(Nat,Nat,k => Nat.add(k,carry),Nat.add(Nat.mul(mass,a),Nat.mul(mass,b)),Nat.mul(mass,Nat.add(a,b)),
            Equal.sym(Nat,Nat.mul(mass,Nat.add(a,b)),Nat.add(Nat.mul(mass,a),Nat.mul(mass,b)),Wide.mul_right_sum(mass,a,b)))))

def record_copies(+n: Nat,allowed: Bool,+wanted: Word(1n+n),+prior: History.Layout(n),+added: Word(1n+n),
  +layouts: History.Histories(n),+tail: History.Histories(n)) ->
  {Laws.copies(n,Con{wanted,prior},History.record(n,allowed,added,layouts,tail)) ==
    Nat.add(Nat.mul(Free.flag(Bool.and(allowed,Match.same_word(1n+n,wanted,added))),Laws.copies(n,prior,layouts)),
      Laws.copies(n,Con{wanted,prior},tail)) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}: attach_copies(n,wanted,prior,added,layouts,tail)

def drop_credit(+flag: Bool) -> {Free.flag(Bool.and(flag,False{})) == 0n : Nat}:
  Equal.cong(Bool,Nat,Free.flag,Bool.and(flag,False{}),False{},
    Equal.sym(Bool,False{},Bool.and(flag,False{}),A.and_false(flag)))

def same_head_gate(+n: Nat,+modulus: Nat,+need: Nat,+options: Free.Row,+fill: Bool,
  +wanted: Word(n),+actual: Word(n),+same: Bool,checked: {Match.same_word(n,wanted,actual) == same : Bool}) ->
  {Free.flag(Bool.and(Laws.permitted(n,modulus,need,options,fill,actual),same)) ==
    Nat.mul(Free.flag(Laws.permitted(n,modulus,need,options,fill,wanted)),Free.flag(same)) : Nat}:
  match same:
    case False{}:
      +allocated = Laws.permitted(n,modulus,need,options,fill,actual)
      +allowed = Laws.permitted(n,modulus,need,options,fill,wanted)
      Equal.trans(Nat,Free.flag(Bool.and(allocated,False{})),Nat.mul(Free.flag(allocated),0n),Nat.mul(Free.flag(allowed),0n),
        MatchProof.flag_product(allocated,False{}),MatchProof.zero_products(Free.flag(allocated),Free.flag(allowed)))
    case True{}:
      +allocated = Laws.permitted(n,modulus,need,options,fill,actual)
      +allowed = Laws.permitted(n,modulus,need,options,fill,wanted)
      Equal.trans(Nat,Free.flag(Bool.and(allocated,True{})),Nat.mul(Free.flag(allocated),1n),Nat.mul(Free.flag(allowed),1n),
        MatchProof.flag_product(allocated,True{}),
        Equal.cong(Word(n),Nat,w => Nat.mul(Free.flag(Laws.permitted(n,modulus,need,options,fill,w)),1n),actual,wanted,
          Equal.sym(Word(n),wanted,actual,MatchProof.word_sound(n,wanted,actual,checked))))

def selected_gate(+n: Nat,+modulus: Nat,+need: Nat,+options: Free.Row,
  +wanted_fill: Bool,+wanted: Word(n),+fill: Bool,+actual: Word(n),+same: Bool,
  checked: {Match.same_word(n,wanted,actual) == same : Bool}) ->
  {Free.flag(Bool.and(Laws.permitted(n,modulus,need,options,fill,actual),
      Bool.and(MatchProof.bit_same(wanted_fill,fill),same))) ==
    Nat.mul(Bool.pick(Nat,MatchProof.bit_same(wanted_fill,fill),
      Free.flag(Laws.permitted(n,modulus,need,options,wanted_fill,wanted)),0n),Free.flag(same)) : Nat}:
  match wanted_fill fill:
    case False{} True{}: drop_credit(Laws.permitted(n,modulus,need,options,True{},actual))
    case True{} False{}: drop_credit(Laws.permitted(n,modulus,need,options,False{},actual))
    case False{} False{}: same_head_gate(n,modulus,need,options,False{},wanted,actual,same,checked)
    case True{} True{}: same_head_gate(n,modulus,need,options,True{},wanted,actual,same,checked)

def branch_copies(+n: Nat,+modulus: Nat,+need: Nat,+options: Free.Row,+wanted_fill: Bool,+wanted: Word(n),
  +prior: History.Layout(n),+fill: Bool,+raw: Words.Bits(),+layouts: History.Histories(n),+tail: History.Histories(n)) ->
  {Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},
      History.record(n,Laws.permitted(n,modulus,need,options,fill,Words.read(n,raw)),WCon{fill,Words.read(n,raw)},layouts,tail)) ==
    Nat.add(Nat.mul(Nat.mul(Bool.pick(Nat,MatchProof.bit_same(wanted_fill,fill),
      Free.flag(Laws.permitted(n,modulus,need,options,wanted_fill,wanted)),0n),MatchProof.row_weight(n,wanted,raw)),
      Laws.copies(n,prior,layouts)),Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},tail)) : Nat}:
  +actual = Words.read(n,raw)
  +same = Match.same_word(n,wanted,actual)
  +permit = Laws.permitted(n,modulus,need,options,fill,actual)
  +row_hit = Match.same_word(1n+n,WCon{wanted_fill,wanted},WCon{fill,actual})
  +tested = Bool.and(MatchProof.bit_same(wanted_fill,fill),same)
  +a = Free.flag(Bool.and(permit,row_hit))
  +b = Free.flag(Bool.and(permit,tested))
  +mask = Bool.pick(Nat,MatchProof.bit_same(wanted_fill,fill),Free.flag(Laws.permitted(n,modulus,need,options,wanted_fill,wanted)),0n)
  +hit = MatchProof.row_weight(n,wanted,raw)
  +c = Nat.mul(mask,hit)
  +mass = Laws.copies(n,prior,layouts)
  +carry = Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},tail)
  +recorded = History.record(n,permit,WCon{fill,actual},layouts,tail)
  Equal.trans(Nat,Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},recorded),Nat.add(Nat.mul(a,mass),carry),
    Nat.add(Nat.mul(c,mass),carry),record_copies(n,permit,WCon{wanted_fill,wanted},prior,WCon{fill,actual},layouts,tail),
    Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(k,mass),carry),a,c,
      Equal.trans(Nat,a,b,c,
        Equal.cong(Bool,Nat,x => Free.flag(Bool.and(permit,x)),row_hit,tested,MatchProof.head_test(n,wanted_fill,fill,wanted,actual)),
        Equal.trans(Nat,b,Nat.mul(mask,Free.flag(same)),c,selected_gate(n,modulus,need,options,wanted_fill,wanted,fill,actual,same,{==}),
          Equal.cong(Nat,Nat,k => Nat.mul(mask,k),Free.flag(same),hit,MatchProof.as_size(same))))))

def both_copies(+n: Nat,+modulus: Nat,+need: Nat,+options: Free.Row,+wanted_fill: Bool,+wanted: Word(n),
  +prior: History.Layout(n),+raw: Words.Bits(),+layouts: History.Histories(n),+tail: History.Histories(n)) ->
  {Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},
      History.record(n,Laws.permitted(n,modulus,need,options,False{},Words.read(n,raw)),WCon{False{},Words.read(n,raw)},layouts,
        History.record(n,Laws.permitted(n,modulus,need,options,True{},Words.read(n,raw)),WCon{True{},Words.read(n,raw)},layouts,tail))) ==
    Nat.add(Nat.mul(Nat.mul(Free.flag(Laws.permitted(n,modulus,need,options,wanted_fill,wanted)),MatchProof.row_weight(n,wanted,raw)),
      Laws.copies(n,prior,layouts)),Laws.copies(n,Con{WCon{wanted_fill,wanted},prior},tail)) : Nat}:
  +needle : History.Layout(n) = Con{WCon{wanted_fill,wanted},prior}
  +actual = Words.read(n,raw)
  +one = History.record(n,Laws.permitted(n,modulus,need,options,True{},actual),WCon{True{},actual},layouts,tail)
  +both = History.record(n,Laws.permitted(n,modulus,need,options,False{},actual),WCon{False{},actual},layouts,one)
  +payment = Free.flag(Laws.permitted(n,modulus,need,options,wanted_fill,wanted))
  +hit = MatchProof.row_weight(n,wanted,raw)
  +mass = Laws.copies(n,prior,layouts)
  +carry = Laws.copies(n,needle,tail)
  +zero_paid = Nat.mul(Nat.mul(Bool.pick(Nat,MatchProof.bit_same(wanted_fill,False{}),payment,0n),hit),mass)
  +one_paid = Nat.mul(Nat.mul(Bool.pick(Nat,MatchProof.bit_same(wanted_fill,True{}),payment,0n),hit),mass)
  +target = Nat.add(Nat.mul(Nat.mul(payment,hit),mass),carry)
  Equal.trans(Nat,Laws.copies(n,needle,both),Nat.add(zero_paid,Laws.copies(n,needle,one)),target,
    branch_copies(n,modulus,need,options,wanted_fill,wanted,prior,False{},raw,layouts,one),
    Equal.trans(Nat,Nat.add(zero_paid,Laws.copies(n,needle,one)),Nat.add(zero_paid,Nat.add(one_paid,carry)),target,
      Equal.cong(Nat,Nat,Nat.add(zero_paid),Laws.copies(n,needle,one),Nat.add(one_paid,carry),
        branch_copies(n,modulus,need,options,wanted_fill,wanted,prior,True{},raw,layouts,tail)),
      MatchProof.split_count(wanted_fill,payment,hit,mass,carry)))

def expanded_copies(+n: Nat,+modulus: Nat,+need: Nat,+options: Free.Row,+fill: Bool,+row: Word(n),
  +prior: History.Layout(n),+layouts: History.Histories(n),words: +List<Words.Bits()>,+tail: History.Histories(n)) ->
  {Laws.copies(n,Con{WCon{fill,row},prior},History.expand(n,modulus,need,options,layouts,words,tail)) ==
    Nat.add(Nat.mul(Nat.mul(Free.flag(Laws.permitted(n,modulus,need,options,fill,row)),MatchProof.row_total(n,row,words)),
      Laws.copies(n,prior,layouts)),Laws.copies(n,Con{WCon{fill,row},prior},tail)) : Nat}:
  match options words:
    case _ Nil{}:
      +carry = Laws.copies(n,Con{WCon{fill,row},prior},tail)
      +mass = Laws.copies(n,prior,layouts)
      +gate = Free.flag(Laws.permitted(n,modulus,need,options,fill,row))
      Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(k,mass),carry),0n,Nat.mul(gate,0n),
        Equal.sym(Nat,Nat.mul(gate,0n),0n,Conv.mul_zero(gate)))
    case Free.Row{zero,one,full,occupied,above} Con{+raw,+rest}:
      +options : Free.Row = Free.Row{zero,one,full,occupied,above}
      +needle : History.Layout(n) = Con{WCon{fill,row},prior}
      +next = History.expand(n,modulus,need,options,layouts,rest,tail)
      +carry = Laws.copies(n,needle,tail)
      +gate = Free.flag(Laws.permitted(n,modulus,need,options,fill,row))
      +mass = Laws.copies(n,prior,layouts)
      +a = MatchProof.row_weight(n,row,raw)
      +b = MatchProof.row_total(n,row,rest)
      +paid = Nat.mul(gate,a)
      +remaining = Nat.mul(gate,b)
      +first = Nat.mul(paid,mass)
      +last = Nat.mul(remaining,mass)
      +source = Laws.copies(n,needle,History.expand(n,modulus,need,options,layouts,Con{raw,rest},tail))
      +middle = Nat.add(Nat.mul(Nat.add(paid,remaining),mass),carry)
      +expected = Nat.add(Nat.mul(Nat.mul(gate,Nat.add(a,b)),mass),carry)
      Equal.trans(Nat,source,Nat.add(first,Laws.copies(n,needle,next)),expected,
        both_copies(n,modulus,need,options,fill,row,prior,raw,layouts,next),
        Equal.trans(Nat,Nat.add(first,Laws.copies(n,needle,next)),Nat.add(first,Nat.add(last,carry)),expected,
          Equal.cong(Nat,Nat,Nat.add(first),Laws.copies(n,needle,next),Nat.add(last,carry),
            expanded_copies(n,modulus,need,options,fill,row,prior,layouts,rest,tail)),
          Equal.trans(Nat,Nat.add(first,Nat.add(last,carry)),middle,expected,
            HistoryProof.combine(paid,remaining,mass,carry),
            Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(k,mass),carry),Nat.add(paid,remaining),Nat.mul(gate,Nat.add(a,b)),
              Equal.sym(Nat,Nat.mul(gate,Nat.add(a,b)),Nat.add(paid,remaining),Wide.mul_right_sum(gate,a,b))))))

def single(+allowed: Bool,+mass: Nat) ->
  {Nat.mul(Nat.mul(Free.flag(allowed),1n),mass) == Bool.pick(Nat,allowed,mass,0n) : Nat}:
  match allowed:
    case False{}: {==}
    case True{}: A.add_zero(mass)

def Laws.codec_free_history_extension_copies(n,modulus,need,options,fill,row,prior,layouts,tail):
  +needle : History.Layout(n) = Con{WCon{fill,row},prior}
  +allowed = Laws.permitted(n,modulus,need,options,fill,row)
  +flag = Free.flag(allowed)
  +mass = Laws.copies(n,prior,layouts)
  +carry = Laws.copies(n,needle,tail)
  +rows = Words.words(n)
  +w = MatchProof.row_total(n,row,rows)
  +start = Laws.copies(n,needle,History.expand(n,modulus,need,options,layouts,rows,tail))
  +base = Nat.add(Nat.mul(Nat.mul(flag,w),mass),carry)
  +unit = Nat.add(Nat.mul(Nat.mul(flag,1n),mass),carry)
  +end = Nat.add(Bool.pick(Nat,allowed,mass,0n),carry)
  Equal.trans(Nat,start,base,end,expanded_copies(n,modulus,need,options,fill,row,prior,layouts,rows,tail),
    Equal.trans(Nat,base,unit,end,
      Equal.cong(Nat,Nat,k => Nat.add(Nat.mul(Nat.mul(flag,k),mass),carry),w,1n,MatchProof.own(n,row)),
      Equal.cong(Nat,Nat,k => Nat.add(k,carry),Nat.mul(Nat.mul(flag,1n),mass),Bool.pick(Nat,allowed,mass,0n),single(allowed,mass))))

def Laws.codec_free_history_output_copies(n,modulus,target,options,fill,row,prior,bins,sources):
  match sources:
    case Nil{}: {==}
    case Con{+source,+rest}:
      +needle : History.Layout(n) = Con{WCon{fill,row},prior}
      +need = Lane.row_residue(modulus,target,source)
      +incoming = History.history_bin(n,source,bins)
      +tail = History.outputs(n,modulus,target,options,bins,rest)
      +payment = Bool.pick(Nat,Laws.permitted(n,modulus,need,options,fill,row),Laws.copies(n,prior,incoming),0n)
      +actual = Laws.copies(n,needle,History.outputs(n,modulus,target,options,bins,Con{source,rest}))
      +sum = Laws.contributions(n,modulus,target,options,fill,row,prior,bins,rest)
      Equal.trans(Nat,actual,Nat.add(payment,Laws.copies(n,needle,tail)),Nat.add(payment,sum),
        Laws.codec_free_history_extension_copies(n,modulus,need,options,fill,row,prior,incoming,tail),
        Equal.cong(Nat,Nat,Nat.add(payment),Laws.copies(n,needle,tail),sum,
          Laws.codec_free_history_output_copies(n,modulus,target,options,fill,row,prior,bins,rest)))

def gate(+quota: Nat,+target: Nat,+source: Nat,+occupied: Nat,+test: Bool,
  fits: {Nat.is_le(quota,3n) == True{} : Bool},destination: {Nat.is_le(target,quota) == True{} : Bool},origin: {Nat.is_le(source,quota) == True{} : Bool}) ->
  {Bool.and(test,Physical.same_lane(Lane.row_residue(1n+quota,target,source),Nat.mod(occupied,1n+quota))) ==
    Bool.and(test,Nat.is_eq(target,Nat.mod(Nat.add(source,occupied),1n+quota))) : Bool}:
  Equal.cong(Bool,Bool,Bool.and(test),Physical.same_lane(Lane.row_residue(1n+quota,target,source),Nat.mod(occupied,1n+quota)),
    Nat.is_eq(target,Nat.mod(Nat.add(source,occupied),1n+quota)),Lane.codec_free_convolve_row_selection(quota,target,source,occupied,fits,destination,origin))

def Laws.codec_free_history_output_gate(n,quota,target,source,options,fill,row,fits,destination,origin):
  match options fill:
    case Free.Row{zero,_,full,occupied,_} False{}:
      +count = Cells.count(n,row)
      gate(quota,target,source,count,Bool.and(zero,Free.allows_row(1n+n,count,full,occupied,True{})),fits,destination,origin)
    case Free.Row{_,one,full,occupied,_} True{}:
      +count = {1n+Cells.count(n,row) : Nat}
      gate(quota,target,source,count,Bool.and(one,Free.allows_row(1n+n,count,full,occupied,True{})),fits,destination,origin)

def source_count(+n: Nat,+prior: History.Layout(n),+bins: Free.Bins<History.Histories(n)>,
  +source: Nat,+mass: Nat,seen: Nat,located: Laws.OneSource(n,prior,bins,source,mass)) ->
  Laws.at_source(n,prior,bins,source,mass,seen):
  match bins seen:
    case _ 0n:
      (a,_,_,_) = located
      a
    case _ 1n:
      (_,b,_,_) = located
      b
    case _ 2n:
      (_,_,c,_) = located
      c
    case Free.Bins{_,_,_,_} 3n+k:
      (_,_,_,d) = located
      d

def choose_count(allowed: Bool,same: Bool,mass: Nat) ->
  {Bool.pick(Nat,allowed,Bool.pick(Nat,same,mass,0n),0n) == Bool.pick(Nat,Bool.and(same,allowed),mass,0n) : Nat}:
  match allowed same:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def source_gate(+n: Nat,+modulus: Nat,+target: Nat,+options: Free.Row,
  +fill: Bool,+row: Word(n),+source: Nat,+seen: Nat) -> Bool:
  Bool.and(Physical.same_lane(seen,source),
    Laws.permitted(n,modulus,Lane.row_residue(modulus,target,seen),options,fill,row))

def selected_sum(+n: Nat,+modulus: Nat,+target: Nat,+options: Free.Row,+fill: Bool,+row: Word(n),
  +source: Nat,+mass: Nat,kept: +List<Nat>) -> Nat:
  match kept:
    case Nil{}: 0n
    case Con{seen,tail}:
      Nat.add(Bool.pick(Nat,source_gate(n,modulus,target,options,fill,row,source,seen),mass,0n),
        selected_sum(n,modulus,target,options,fill,row,source,mass,tail))

def substitute_sources(+n: Nat,+modulus: Nat,+target: Nat,+options: Free.Row,+fill: Bool,+row: Word(n),
  +prior: History.Layout(n),+bins: Free.Bins<History.Histories(n)>,+source: Nat,+mass: Nat,
  +located: Laws.OneSource(n,prior,bins,source,mass),kept: +List<Nat>) ->
  {Laws.contributions(n,modulus,target,options,fill,row,prior,bins,kept) ==
    selected_sum(n,modulus,target,options,fill,row,source,mass,kept) : Nat}:
  match kept:
    case Nil{}: {==}
    case Con{+seen,+tail}:
      +allowed = Laws.permitted(n,modulus,Lane.row_residue(modulus,target,seen),options,fill,row)
      +same = Physical.same_lane(seen,source)
      +raw = Laws.copies(n,prior,History.history_bin(n,seen,bins))
      +picked = Bool.pick(Nat,same,mass,0n)
      +term = Bool.pick(Nat,allowed,raw,0n)
      +chosen = Bool.pick(Nat,Bool.and(same,allowed),mass,0n)
      +expect = selected_sum(n,modulus,target,options,fill,row,source,mass,tail)
      Eq.sum_exact(term,Laws.contributions(n,modulus,target,options,fill,row,prior,bins,tail),chosen,expect,
        Equal.trans(Nat,term,Bool.pick(Nat,allowed,picked,0n),chosen,
          Equal.cong(Nat,Nat,x => Bool.pick(Nat,allowed,x,0n),raw,picked,source_count(n,prior,bins,source,mass,seen,located)),
          choose_count(allowed,same,mass)),
        substitute_sources(n,modulus,target,options,fill,row,prior,bins,source,mass,located,tail))

def pick_source(+n: Nat,radix: Residue.Radix,source: Nat,+target: Nat,+options: Free.Row,+fill: Bool,+row: Word(n),+mass: Nat,
  valid: {Nat.is_le(source,Residue.quota(radix)) == True{} : Bool}) ->
  {selected_sum(n,1n+Residue.quota(radix),target,options,fill,row,source,mass,Lane.lanes(radix)) ==
    Bool.pick(Nat,Laws.permitted(n,1n+Residue.quota(radix),Lane.row_residue(1n+Residue.quota(radix),target,source),options,fill,row),mass,0n) : Nat}:
  match radix source:
    case Residue.Mod1{} 0n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,1n,Lane.row_residue(1n,target,0n),options,fill,row),mass,0n))
    case Residue.Mod2{} 0n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,2n,Lane.row_residue(2n,target,0n),options,fill,row),mass,0n))
    case Residue.Mod2{} 1n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,2n,Lane.row_residue(2n,target,1n),options,fill,row),mass,0n))
    case Residue.Mod4{} 0n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,4n,Lane.row_residue(4n,target,0n),options,fill,row),mass,0n))
    case Residue.Mod4{} 1n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,4n,Lane.row_residue(4n,target,1n),options,fill,row),mass,0n))
    case Residue.Mod4{} 2n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,4n,Lane.row_residue(4n,target,2n),options,fill,row),mass,0n))
    case Residue.Mod4{} 3n: A.add_zero(Bool.pick(Nat,Laws.permitted(n,4n,Lane.row_residue(4n,target,3n),options,fill,row),mass,0n))
    case Residue.Mod1{} 1n+k:
      Empty.absurd({selected_sum(n,1n,target,options,fill,row,1n+k,mass,Lane.lanes(Residue.Mod1{})) ==
        Bool.pick(Nat,Laws.permitted(n,1n,Lane.row_residue(1n,target,1n+k),options,fill,row),mass,0n) : Nat},A.false_true(valid))
    case Residue.Mod2{} 2n+k:
      Empty.absurd({selected_sum(n,2n,target,options,fill,row,2n+k,mass,Lane.lanes(Residue.Mod2{})) ==
        Bool.pick(Nat,Laws.permitted(n,2n,Lane.row_residue(2n,target,2n+k),options,fill,row),mass,0n) : Nat},A.false_true(valid))
    case Residue.Mod4{} 4n+k:
      Empty.absurd({selected_sum(n,4n,target,options,fill,row,4n+k,mass,Lane.lanes(Residue.Mod4{})) ==
        Bool.pick(Nat,Laws.permitted(n,4n,Lane.row_residue(4n,target,4n+k),options,fill,row),mass,0n) : Nat},A.false_true(valid))

def Laws.codec_free_history_single_source_copies(n,radix,source,target,options,fill,row,prior,bins,mass,valid,located):
  +mod = {1n+Residue.quota(radix) : Nat}
  +lanes = Lane.lanes(radix)
  +needle : History.Layout(n) = Con{WCon{fill,row},prior}
  +actual = Laws.copies(n,needle,History.outputs(n,mod,target,options,bins,lanes))
  +before = Laws.contributions(n,mod,target,options,fill,row,prior,bins,lanes)
  +middle = selected_sum(n,mod,target,options,fill,row,source,mass,lanes)
  +result = Bool.pick(Nat,Laws.permitted(n,mod,Lane.row_residue(mod,target,source),options,fill,row),mass,0n)
  Equal.trans(Nat,actual,before,result,Laws.codec_free_history_output_copies(n,mod,target,options,fill,row,prior,bins,lanes),
    Equal.trans(Nat,before,middle,result,substitute_sources(n,mod,target,options,fill,row,prior,bins,source,mass,located,lanes),
      pick_source(n,radix,source,target,options,fill,row,mass,valid)))

def Laws.codec_free_history_effective_copies(n,depth,leading,need,wanted,bins):
  match leading need bins:
    case False{} _ _: {==}
    case True{} 0n Free.Bins{_,_,_,_}: {==}
    case True{} 1n Free.Bins{_,_,_,_}: {==}
    case True{} 2n Free.Bins{_,_,_,_}: {==}
    case True{} 3n+k Free.Bins{_,_,_,_}: {==}
