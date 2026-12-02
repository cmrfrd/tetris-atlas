import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecFreeRows.bend as Free
import ./Arithmetic.bend as A
import ./CodecFreeConvolutionLaws.bend as Conv
import ./CodecFreeHistoryCopies.bend as CopyProof
import ./CodecFreeHistoryCopiesLaws.bend as Copies
import ./CodecFreeHistoryLaws.bend as History
import ./CodecFreePhysical.bend as PhysicalProof
import ./CodecFreePhysicalLaws.bend as Physical
import ./CodecFactorOrder.bend as Factor
import ./CodecFreeReplayLaws.bend as Laws
import ./CodecResidualResidueLaws.bend as Residue
import ./CodecResidualNatural.bend as Natural
import ./CodecQuery.bend as Q
import ./CodecRowSweepOccurrence.bend as MatchProof
import ./CodecRowSweepOccurrenceLaws.bend as Match
import ./CodecRowSweepTraceLaws.bend as Trace
import ./CodecWide.bend as Wide
import ./Equality.bend as Eq

def count_zero(n: Nat) -> {Cells.count(n,Word.zero(n)) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n++k: count_zero(k)

def started_word(+n: Nat,options: Free.Row,word: Word(1n+n)) -> Bool:
  WCon{fill,cells} = word
  Copies.started_test(n,options,fill,cells)

def zero_row_gate(zero: Bool,full: Bool) ->
  {Bool.and(zero,Bool.and(Bool.not(Bool.and(full,False{})),False{})) == False{} : Bool}:
  match zero full:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def zero_cannot_start(+n: Nat,+options: Free.Row,
  empty: {Free.may_be_empty(options) == True{} : Bool}) ->
  {started_word(n,options,Word.zero(1n+n)) == False{} : Bool}:
  match options:
    case Free.Row{+zero,one,+full,False{},above}:
      +count = Cells.count(n,Word.zero(n))
      Equal.trans(Bool,started_word(n,options,Word.zero(1n+n)),Bool.and(zero,Free.allows_row(1n+n,0n,full,False{},True{})),False{},
        Equal.cong(Nat,Bool,x => Bool.and(zero,Free.allows_row(1n+n,x,full,False{},True{})),count,0n,count_zero(n)),
        zero_row_gate(zero,full))
    case Free.Row{+zero,one,full,True{},above}:
      Empty.absurd({started_word(n,options,Word.zero(1n+n)) == False{} : Bool},
        A.false_true(Equal.trans(Bool,False{},Bool.and(zero,False{}),True{},A.and_false(zero),empty)))

def cannot_start(+n: Nat,+options: Free.Row,+word: Word(1n+n),
  +empty: {Laws.keep_zero(n,options,word) == True{} : Bool}) ->
  {started_word(n,options,word) == False{} : Bool}:
  +allowed = Free.may_be_empty(options)
  +zero = Word.zero(1n+n)
  +same = Match.same_word(1n+n,word,zero)
  Equal.trans(Bool,started_word(n,options,word),started_word(n,options,zero),False{},
    Equal.cong(Word(1n+n),Bool,w => started_word(n,options,w),word,zero,
      MatchProof.word_sound(1n+n,word,zero,Eq.and_right(allowed,same,empty))),
    zero_cannot_start(n,options,Eq.and_left(allowed,same,empty)))

def leading_gate(+n: Nat,+depth: Nat,flag: Bool,+wanted: History.Layout(n)) ->
  {Copies.leading_match(n,depth,flag,0n,wanted) == Bool.and(flag,Match.same_rows(n,wanted,History.zero_rows(n,depth))) : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def and_unit(flag: Bool) -> {flag == Bool.and(flag,True{}) : Bool}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def move_empty_check(+flag: Bool,+may: Bool,+head: Bool,+tail: Bool) ->
  {Bool.and(Bool.and(flag,may),Bool.and(head,tail)) == Bool.and(Bool.and(flag,tail),Bool.and(may,head)) : Bool}:
  match flag may head:
    case False{} _ _: {==}
    case True{} False{} _: A.and_false(tail)
    case True{} True{} False{}: A.and_false(tail)
    case True{} True{} True{}:
      Equal.cong(Bool,Bool,x => x,tail,Bool.and(tail,True{}),and_unit(tail))

def leading_update(+n: Nat,+depth: Nat,+options: Free.Row,+flag: Bool,+word: Word(1n+n),+prior: History.Layout(n)) ->
  {Copies.leading_match(n,1n+depth,Bool.and(flag,Free.may_be_empty(options)),0n,Con{word,prior}) ==
    Bool.and(Copies.leading_match(n,depth,flag,0n,prior),Laws.keep_zero(n,options,word)) : Bool}:
  +may = Free.may_be_empty(options)
  +head = Match.same_word(1n+n,word,Word.zero(1n+n))
  +tail = Match.same_rows(n,prior,History.zero_rows(n,depth))
  +new_flag = Bool.and(flag,may)
  +keep = Laws.keep_zero(n,options,word)
  +base = Bool.and(new_flag,Bool.and(head,tail))
  +expected = Bool.and(Copies.leading_match(n,depth,flag,0n,prior),keep)
  Equal.trans(Bool,Copies.leading_match(n,1n+depth,new_flag,0n,Con{word,prior}),base,expected,
    leading_gate(n,1n+depth,new_flag,Con{word,prior}),
    Equal.trans(Bool,base,Bool.and(Bool.and(flag,tail),keep),expected,move_empty_check(flag,may,head,tail),
      Equal.cong(Bool,Bool,b => Bool.and(b,keep),Bool.and(flag,tail),Copies.leading_match(n,depth,flag,0n,prior),
        Equal.sym(Bool,Copies.leading_match(n,depth,flag,0n,prior),Bool.and(flag,tail),leading_gate(n,depth,flag,prior)))))

def next_leading(prior: Laws.Status,+start: Bool,+keep: Bool,+next: Nat,
  disjoint: {keep == True{} : Bool} -> {start == False{} : Bool}) ->
  {Bool.and(Laws.leading(prior),keep) == Laws.leading(Laws.step(prior,start,keep,next)) : Bool}:
  match prior start keep:
    case Laws.Rejected{} _ _: {==}
    case Laws.Started{_} False{} _: {==}
    case Laws.Started{_} True{} _: {==}
    case Laws.Leading{} False{} False{}: {==}
    case Laws.Leading{} False{} True{}: {==}
    case Laws.Leading{} True{} False{}: {==}
    case Laws.Leading{} True{} True{}:
      Empty.absurd({True{} == False{} : Bool},A.false_true(Equal.sym(Bool,True{},False{},disjoint({==}))))

def pick_zero(flag: Bool) -> {Bool.pick(Nat,flag,0n,0n) == 0n : Nat}:
  match flag:
    case False{}: {==}
    case True{}: {==}

def leading_slot(+n: Nat,+depth: Nat,+wanted: History.Layout(n),flag: Bool,need: Nat) ->
  {Free.flag(Copies.leading_match(n,depth,flag,need,wanted)) ==
    Bool.pick(Nat,Physical.same_lane(need,0n),Free.flag(Copies.leading_match(n,depth,flag,0n,wanted)),0n) : Nat}:
  match flag need:
    case _ 0n: {==}
    case False{} 1n+k: Equal.sym(Nat,Bool.pick(Nat,Physical.same_lane(1n+k,0n),0n,0n),0n,pick_zero(Physical.same_lane(1n+k,0n)))
    case True{} 1n: {==}
    case True{} 2n: {==}
    case True{} 3n+k: {==}

def merge_effective(status: Laws.Status,+need: Nat) ->
  {Nat.add(Bool.pick(Nat,Physical.same_lane(need,0n),Free.flag(Laws.leading(status)),0n),
      Bool.pick(Nat,Physical.same_lane(need,Laws.residue(status)),Laws.started_mass(status),0n)) ==
    Bool.pick(Nat,Physical.same_lane(need,Laws.residue(status)),Laws.mass(status),0n) : Nat}:
  match status:
    case Laws.Rejected{}:
      +test = Physical.same_lane(need,0n)
      +zero = Bool.pick(Nat,test,0n,0n)
      Equal.trans(Nat,Nat.add(zero,zero),Nat.add(zero,0n),zero,
        Equal.cong(Nat,Nat,Nat.add(zero),zero,0n,pick_zero(test)),A.add_zero(zero))
    case Laws.Leading{}:
      +test = Physical.same_lane(need,0n)
      +one = Bool.pick(Nat,test,1n,0n)
      +zero = Bool.pick(Nat,test,0n,0n)
      Equal.trans(Nat,Nat.add(one,zero),Nat.add(one,0n),one,
        Equal.cong(Nat,Nat,Nat.add(one),zero,0n,pick_zero(test)),A.add_zero(one))
    case Laws.Started{residue}:
      +test = Physical.same_lane(need,0n)
      +mass = Bool.pick(Nat,Physical.same_lane(need,residue),1n,0n)
      Equal.cong(Nat,Nat,x => Nat.add(x,mass),Bool.pick(Nat,test,0n,0n),0n,pick_zero(test))

def effective_at(+n: Nat,+depth: Nat,+prior: History.Layout(n),+flag: Bool,+bins: Free.Bins<History.Histories(n)>,
  +status: Laws.Status,+need: Nat,lead: {Copies.leading_match(n,depth,flag,0n,prior) == Laws.leading(status) : Bool},
  located: Copies.OneSource(n,prior,bins,Laws.residue(status),Laws.started_mass(status))) ->
  Copies.at_source(n,prior,History.effective(n,depth,flag,bins),Laws.residue(status),Laws.mass(status),need):
  +effective = History.effective(n,depth,flag,bins)
  +base = Copies.copies(n,prior,History.history_bin(n,need,bins))
  +raw = Free.flag(Copies.leading_match(n,depth,flag,need,prior))
  +selection = Physical.same_lane(need,0n)
  +opt = Bool.pick(Nat,selection,Free.flag(Copies.leading_match(n,depth,flag,0n,prior)),0n)
  +shown = Bool.pick(Nat,selection,Free.flag(Laws.leading(status)),0n)
  +keep = Bool.pick(Nat,Physical.same_lane(need,Laws.residue(status)),Laws.started_mass(status),0n)
  +result = Bool.pick(Nat,Physical.same_lane(need,Laws.residue(status)),Laws.mass(status),0n)
  Equal.trans(Nat,Copies.copies(n,prior,History.history_bin(n,need,effective)),Nat.add(raw,base),result,
    Copies.codec_free_history_effective_copies(n,depth,flag,need,prior,bins),
    Equal.trans(Nat,Nat.add(raw,base),Nat.add(shown,keep),result,
      Q.sum_exact(raw,base,shown,keep,
        Equal.trans(Nat,raw,opt,shown,leading_slot(n,depth,prior,flag,need),
          Equal.cong(Bool,Nat,b => Bool.pick(Nat,selection,Free.flag(b),0n),Copies.leading_match(n,depth,flag,0n,prior),Laws.leading(status),lead)),
        CopyProof.source_count(n,prior,bins,Laws.residue(status),Laws.started_mass(status),need,located)),
      merge_effective(status,need)))

def effective_located(+n: Nat,+depth: Nat,+prior: History.Layout(n),+flag: Bool,+bins: Free.Bins<History.Histories(n)>,
  +status: Laws.Status,+lead: {Copies.leading_match(n,depth,flag,0n,prior) == Laws.leading(status) : Bool},
  +located: Copies.OneSource(n,prior,bins,Laws.residue(status),Laws.started_mass(status))) ->
  Copies.OneSource(n,prior,History.effective(n,depth,flag,bins),Laws.residue(status),Laws.mass(status)):
  (effective_at(n,depth,prior,flag,bins,status,0n,lead,located),
   effective_at(n,depth,prior,flag,bins,status,1n,lead,located),
   effective_at(n,depth,prior,flag,bins,status,2n,lead,located),
   effective_at(n,depth,prior,flag,bins,status,3n,lead,located))

def residue_bound(prior: Laws.Status,started: Bool,keep: Bool,+next: Nat,+quota: Nat,
  bound: {Nat.is_le(next,quota) == True{} : Bool}) ->
  {Nat.is_le(Laws.residue(Laws.step(prior,started,keep,next)),quota) == True{} : Bool}:
  match prior started keep:
    case Laws.Rejected{} _ _: A.zero_le(quota)
    case Laws.Started{_} True{} _: bound
    case Laws.Started{_} False{} _: A.zero_le(quota)
    case Laws.Leading{} True{} _: bound
    case Laws.Leading{} False{} True{}: A.zero_le(quota)
    case Laws.Leading{} False{} False{}: A.zero_le(quota)

def lane_eq(+a: Nat,+b: Nat,a_ok: {Nat.is_le(a,3n) == True{} : Bool},b_ok: {Nat.is_le(b,3n) == True{} : Bool}) ->
  {Nat.is_eq(a,b) == Physical.same_lane(a,b) : Bool}:
  +x = Physical.lane(a)
  +y = Physical.lane(b)
  Equal.trans(Bool,Nat.is_eq(a,b),Nat.is_eq(x,b),Nat.is_eq(x,y),
    Equal.cong(Nat,Bool,k => Nat.is_eq(k,b),a,x,Equal.sym(Nat,x,a,PhysicalProof.exact_lane(a,a_ok))),
    Equal.cong(Nat,Bool,Nat.is_eq(x),b,y,Equal.sym(Nat,y,b,PhysicalProof.exact_lane(b,b_ok))))

def matching_mass(prior: Laws.Status,+started: Bool,+keep: Bool,+next: Nat,+target: Nat) ->
  {Bool.pick(Nat,Bool.and(started,Physical.same_lane(target,next)),Laws.mass(prior),0n) ==
    Bool.pick(Nat,Physical.same_lane(target,Laws.residue(Laws.step(prior,started,keep,next))),
      Laws.started_mass(Laws.step(prior,started,keep,next)),0n) : Nat}:
  match prior started keep:
    case Laws.Rejected{} _ _:
      +test = Physical.same_lane(target,0n)
      Equal.trans(Nat,Bool.pick(Nat,Bool.and(started,Physical.same_lane(target,next)),0n,0n),0n,Bool.pick(Nat,test,0n,0n),
        pick_zero(Bool.and(started,Physical.same_lane(target,next))),Equal.sym(Nat,Bool.pick(Nat,test,0n,0n),0n,pick_zero(test)))
    case Laws.Started{_} True{} _: {==}
    case Laws.Leading{} True{} _: {==}
    case Laws.Started{_} False{} _:
      +test = Physical.same_lane(target,0n)
      Equal.sym(Nat,Bool.pick(Nat,test,0n,0n),0n,pick_zero(test))
    case Laws.Leading{} False{} False{}:
      +test = Physical.same_lane(target,0n)
      Equal.sym(Nat,Bool.pick(Nat,test,0n,0n),0n,pick_zero(test))
    case Laws.Leading{} False{} True{}:
      +test = Physical.same_lane(target,0n)
      Equal.sym(Nat,Bool.pick(Nat,test,0n,0n),0n,pick_zero(test))

def output_location(+n: Nat,+radix: Residue.Radix,+target: Nat,+options: Free.Row,+fill: Bool,+cells: Word(n),
  +prior: History.Layout(n),+status: Laws.Status,+bins: Free.Bins<History.Histories(n)>,
  +target_ok: {Nat.is_le(target,Residue.quota(radix)) == True{} : Bool},
  +source_ok: {Nat.is_le(Laws.residue(status),Residue.quota(radix)) == True{} : Bool},
  located: Copies.OneSource(n,prior,bins,Laws.residue(status),Laws.mass(status))) ->
  {Copies.copies(n,Con{WCon{fill,cells},prior},History.outputs(n,1n+Residue.quota(radix),target,options,bins,Conv.lanes(radix))) ==
    Bool.pick(Nat,Physical.same_lane(target,Laws.residue(Laws.row_step(n,Residue.quota(radix),options,fill,cells,status))),
      Laws.started_mass(Laws.row_step(n,Residue.quota(radix),options,fill,cells,status)),0n) : Nat}:
  +word : Word(1n+n) = WCon{fill,cells}
  +needle : History.Layout(n) = Con{word,prior}
  +quota = Residue.quota(radix)
  +mod = {1n+quota : Nat}
  +source = Laws.residue(status)
  +pop = Cells.count(1n+n,word)
  +filled = Nat.add(source,pop)
  +dest = Nat.mod(filled,mod)
  +test = Copies.started_test(n,options,fill,cells)
  +keep = Laws.keep_zero(n,options,word)
  +next = Laws.step(status,test,keep,dest)
  +allowed = Copies.permitted(n,mod,Conv.row_residue(mod,target,source),options,fill,cells)
  +actual = Copies.copies(n,needle,History.outputs(n,mod,target,options,bins,Conv.lanes(radix)))
  +picked = Bool.pick(Nat,allowed,Laws.mass(status),0n)
  +direct = Bool.pick(Nat,Bool.and(test,Nat.is_eq(target,dest)),Laws.mass(status),0n)
  +aligned = Bool.pick(Nat,Bool.and(test,Physical.same_lane(target,dest)),Laws.mass(status),0n)
  +expected = Bool.pick(Nat,Physical.same_lane(target,Laws.residue(next)),Laws.started_mass(next),0n)
  +width = Natural.bounded_quota(radix)
  Equal.trans(Nat,actual,picked,expected,
    Copies.codec_free_history_single_source_copies(n,radix,source,target,options,fill,cells,prior,bins,Laws.mass(status),source_ok,located),
    Equal.trans(Nat,picked,direct,expected,
      Equal.cong(Bool,Nat,ok => Bool.pick(Nat,ok,Laws.mass(status),0n),allowed,Bool.and(test,Nat.is_eq(target,dest)),
        Copies.codec_free_history_output_gate(n,quota,target,source,options,fill,cells,width,target_ok,source_ok)),
      Equal.trans(Nat,direct,aligned,expected,
        Equal.cong(Bool,Nat,ok => Bool.pick(Nat,Bool.and(test,ok),Laws.mass(status),0n),
          Nat.is_eq(target,dest),Physical.same_lane(target,dest),
          lane_eq(target,dest,A.le_trans(target,quota,3n,target_ok,width),
            A.le_trans(dest,quota,3n,Wide.division_remainder_fits(quota,filled),width))),
        matching_mass(status,test,keep,dest,target))))

def separated(+a: Nat,+b: Nat,order: {Nat.is_le(1n+a,b) == True{} : Bool}) ->
  {Nat.is_eq(b,a) == False{} : Bool}:
  match a b:
    case 0n 1n+k: {==}
    case 1n++j 1n++k: separated(j,k,order)
    case _ 0n: Empty.absurd({Nat.is_eq(0n,a) == False{} : Bool},A.false_true(order))

def row_step_bound(+n: Nat,+quota: Nat,+options: Free.Row,+fill: Bool,+cells: Word(n),+status: Laws.Status) ->
  {Nat.is_le(Laws.residue(Laws.row_step(n,quota,options,fill,cells,status)),quota) == True{} : Bool}:
  +word : Word(1n+n) = WCon{fill,cells}
  +raw = Nat.add(Laws.residue(status),Cells.count(1n+n,word))
  residue_bound(status,Copies.started_test(n,options,fill,cells),Laws.keep_zero(n,options,word),
    Nat.mod(raw,1n+quota),quota,Wide.division_remainder_fits(quota,raw))

def unused_lane(+quota: Nat,+target: Nat,+status: Laws.Status,
  +width: {Nat.is_le(quota,3n) == True{} : Bool},target_ok: {Nat.is_le(target,3n) == True{} : Bool},
  +source_ok: {Nat.is_le(Laws.residue(status),quota) == True{} : Bool},excluded: {Nat.is_le(1n+quota,target) == True{} : Bool}) ->
  {0n == Bool.pick(Nat,Physical.same_lane(target,Laws.residue(status)),Laws.started_mass(status),0n) : Nat}:
  +r = Laws.residue(status)
  +test = Physical.same_lane(target,r)
  +gate = Equal.trans(Bool,False{},Nat.is_eq(target,r),test,
    Equal.sym(Bool,Nat.is_eq(target,r),False{},separated(r,target,A.le_trans(1n+r,1n+quota,target,source_ok,excluded))),
    lane_eq(target,r,target_ok,A.le_trans(r,quota,3n,source_ok,width)))
  Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,Laws.started_mass(status),0n),False{},test,gate)

def update_bins(+n: Nat,radix: Residue.Radix,+options: Free.Row,+fill: Bool,+cells: Word(n),
  +prior: History.Layout(n),+status: Laws.Status,+bins: Free.Bins<History.Histories(n)>,
  +valid: {Nat.is_le(Laws.residue(status),Residue.quota(radix)) == True{} : Bool},
  +located: Copies.OneSource(n,prior,bins,Laws.residue(status),Laws.mass(status))) ->
  Copies.OneSource(n,Con{WCon{fill,cells},prior},History.extend_bins(n,radix,options,bins),
    Laws.residue(Laws.row_step(n,Residue.quota(radix),options,fill,cells,status)),
    Laws.started_mass(Laws.row_step(n,Residue.quota(radix),options,fill,cells,status))):
  match radix:
    case Residue.Mod1{}:
      +next = Laws.row_step(n,0n,options,fill,cells,status)
      +bound = row_step_bound(n,0n,options,fill,cells,status)
      (output_location(n,Residue.Mod1{},0n,options,fill,cells,prior,status,bins,{==},valid,located),
       unused_lane(0n,1n,next,{==},{==},bound,{==}),
       unused_lane(0n,2n,next,{==},{==},bound,{==}),
       unused_lane(0n,3n,next,{==},{==},bound,{==}))
    case Residue.Mod2{}:
      +next = Laws.row_step(n,1n,options,fill,cells,status)
      +bound = row_step_bound(n,1n,options,fill,cells,status)
      (output_location(n,Residue.Mod2{},0n,options,fill,cells,prior,status,bins,{==},valid,located),
       output_location(n,Residue.Mod2{},1n,options,fill,cells,prior,status,bins,{==},valid,located),
       unused_lane(1n,2n,next,{==},{==},bound,{==}),
       unused_lane(1n,3n,next,{==},{==},bound,{==}))
    case Residue.Mod4{}:
      (output_location(n,Residue.Mod4{},0n,options,fill,cells,prior,status,bins,{==},valid,located),
       output_location(n,Residue.Mod4{},1n,options,fill,cells,prior,status,bins,{==},valid,located),
       output_location(n,Residue.Mod4{},2n,options,fill,cells,prior,status,bins,{==},valid,located),
       output_location(n,Residue.Mod4{},3n,options,fill,cells,prior,status,bins,{==},valid,located))

def Laws.codec_free_replay_step_location(n,depth,radix,options,fill,cells,prior,status,population,valid,exact):
  History.Population{+flag,+bins} = population
  (+lead,+receipt) = exact
  +word : Word(1n+n) = WCon{fill,cells}
  +needle : History.Layout(n) = Con{word,prior}
  +opts = Free.may_be_empty(options)
  +keep = Laws.keep_zero(n,options,word)
  +start = Copies.started_test(n,options,fill,cells)
  +old = Copies.leading_match(n,depth,flag,0n,prior)
  +saved = History.effective(n,depth,flag,bins)
  +next = Laws.row_step(n,Residue.quota(radix),options,fill,cells,status)
  +count = Cells.count(1n+n,word)
  +dest = Nat.mod(Nat.add(Laws.residue(status),count),1n+Residue.quota(radix))
  +lead_next = Equal.trans(Bool,Copies.leading_match(n,1n+depth,Bool.and(flag,opts),0n,needle),Bool.and(old,keep),Laws.leading(next),
    leading_update(n,depth,options,flag,word,prior),
    Equal.trans(Bool,Bool.and(old,keep),Bool.and(Laws.leading(status),keep),Laws.leading(next),
      Equal.cong(Bool,Bool,x => Bool.and(x,keep),old,Laws.leading(status),lead),
      next_leading(status,start,keep,dest,allowed => cannot_start(n,options,word,allowed))))
  (lead_next,update_bins(n,radix,options,fill,cells,prior,status,saved,valid,
    effective_located(n,depth,prior,flag,bins,status,lead,receipt)))

def replay_bound(+n: Nat,+radix: Residue.Radix,+context: Trace.Context,wanted: History.Layout(n),+at: Nat) ->
  {Nat.is_le(Laws.residue(Laws.replay(n,radix,context,wanted,at)),Residue.quota(radix)) == True{} : Bool}:
  match wanted:
    case Nil{}: A.zero_le(Residue.quota(radix))
    case Con{WCon{fill,cells},prior}:
      row_step_bound(n,Residue.quota(radix),Trace.row(context,at),fill,cells,Laws.replay(n,radix,context,prior,1n+at))

def Exact(+n: Nat,+radix: Residue.Radix,+context: Trace.Context,+at: Nat,+depth: Nat,+population: History.Population<n>) -> Type:
  @+wanted: History.Layout(n) -> @_:{List.length(&2,Word(1n+n),wanted) == depth : Nat} ->
    Laws.located(n,depth,wanted,Laws.replay(n,radix,context,wanted,at),population)

def next_exact(+n: Nat,+radix: Residue.Radix,+context: Trace.Context,+at: Nat,+depth: Nat,+population: History.Population<n>,
  exact: Exact(n,radix,context,1n+at,depth,population),+wanted: History.Layout(n),
  sized: {List.length(&2,Word(1n+n),wanted) == 1n+depth : Nat}) ->
  Laws.located(n,1n+depth,wanted,Laws.replay(n,radix,context,wanted,at),
    History.advance(n,depth,radix,Trace.row(context,at),population)):
  match wanted:
    case Nil{}:
      Empty.absurd(Laws.located(n,1n+depth,[],Laws.replay(n,radix,context,[],at),History.advance(n,depth,radix,Trace.row(context,at),population)),
        Factor.impossible_zero(depth,sized))
    case Con{WCon{+fill,+cells},+prior}:
      +length = List.length(&2,Word(1n+n),prior)
      +status = Laws.replay(n,radix,context,prior,1n+at)
      Laws.codec_free_replay_step_location(n,depth,radix,Trace.row(context,at),fill,cells,prior,status,population,
        replay_bound(n,radix,context,prior,1n+at),exact(prior,Equal.cong(Nat,Nat,MatchProof.predecessor,1n+length,1n+depth,sized)))

def run_exact(+left: Nat,+n: Nat,+radix: Residue.Radix,+context: Trace.Context,+depth: Nat,+population: History.Population<n>,
  known: Exact(n,radix,context,left,depth,population)) ->
  Exact(n,radix,context,0n,Nat.add(depth,left),History.run(n,left,depth,radix,context,population)):
  match left:
    case 0n:
      %Equal.sym(Nat,Nat.add(depth,0n),depth,A.add_zero(depth)) : Exact(n,radix,context,0n,_,population)
      known
    case 1n++k:
      %Equal.sym(Nat,Nat.add(depth,1n+k),1n+Nat.add(depth,k),A.add_succ(depth,k)) :
        Exact(n,radix,context,0n,_,History.run(n,k,1n+depth,radix,context,History.advance(n,depth,radix,Trace.row(context,k),population)))
      run_exact(k,n,radix,context,1n+depth,History.advance(n,depth,radix,Trace.row(context,k),population),
        +layout => sized => next_exact(n,radix,context,k,depth,population,known,layout,sized))

def empty_seed(+n: Nat,+radix: Residue.Radix,+context: Trace.Context,+at: Nat,+wanted: History.Layout(n),
  sized: {List.length(&2,Word(1n+n),wanted) == 0n : Nat}) ->
  Laws.located(n,0n,wanted,Laws.replay(n,radix,context,wanted,at),Laws.initial(n)):
  match wanted:
    case Nil{}: ({==},({==},{==},{==},{==}))
    case Con{_,+tail}:
      +length = List.length(&2,Word(1n+n),tail)
      Empty.absurd(Laws.located(n,0n,wanted,Laws.replay(n,radix,context,wanted,at),Laws.initial(n)),
        Factor.impossible_zero(length,Equal.sym(Nat,1n+length,0n,sized)))

def readout_exact(+n: Nat,+rows: Nat,+radix: Residue.Radix,+need: Nat,+wanted: History.Layout(n),+status: Laws.Status,
  +population: History.Population<n>,source_ok: {Nat.is_le(Laws.residue(status),Residue.quota(radix)) == True{} : Bool},
  supported: {Nat.is_le(need,Residue.quota(radix)) == True{} : Bool},located: Laws.located(n,rows,wanted,status,population)) ->
  {Copies.copies(n,wanted,History.readout(n,rows,need,population)) ==
    Bool.pick(Nat,Nat.is_eq(need,Laws.residue(status)),Laws.mass(status),0n) : Nat}:
  History.Population{+flag,+bins} = population
  (lead,proofs) = located
  +radix_tail = Residue.quota(radix)
  +source = Laws.residue(status)
  +count = Laws.mass(status)
  +width = Natural.bounded_quota(radix)
  +actual = Copies.copies(n,wanted,History.readout(n,rows,need,population))
  +middle = Bool.pick(Nat,Physical.same_lane(need,source),count,0n)
  +expected = Bool.pick(Nat,Nat.is_eq(need,source),count,0n)
  Equal.trans(Nat,actual,middle,expected,effective_at(n,rows,wanted,flag,bins,status,need,lead,proofs),
    Equal.cong(Bool,Nat,bool => Bool.pick(Nat,bool,count,0n),Physical.same_lane(need,source),Nat.is_eq(need,source),
      Equal.sym(Bool,Nat.is_eq(need,source),Physical.same_lane(need,source),
        lane_eq(need,source,A.le_trans(need,radix_tail,3n,supported,width),A.le_trans(source,radix_tail,3n,source_ok,width)))))

def Laws.codec_free_replay_occurrences(n,rows,radix,context,wanted,need,sized,supported):
  +initial = Laws.initial(n)
  +status = Laws.replay(n,radix,context,wanted,0n)
  +final = History.run(n,rows,0n,radix,context,initial)
  readout_exact(n,rows,radix,need,wanted,status,final,replay_bound(n,radix,context,wanted,0n),supported,
    run_exact(rows,n,radix,context,0n,initial,+layout => length => empty_seed(n,radix,context,rows,layout,length))(wanted,sized))
