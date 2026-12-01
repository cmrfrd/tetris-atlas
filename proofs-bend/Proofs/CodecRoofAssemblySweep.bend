import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyChoices.bend as ChoiceProof
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblyMembers.bend as MemberProof
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofLowerSweep.bend as LowerProof
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofAssemblySweepLaws.bend as Laws

def Exact(+layout: Assembly.Layout,left: Nat,+index: Nat,+bins: Assembly.Bins,+expected: Maybe<&2,Nat>) -> Data:
  match left:
    case 0n: Unit
    case 1n+k: Sigma<&2,&2,{Members.multiplicity(layout,Assembly.bucket(bins,index)) == Laws.measure(expected,index) : Nat},_ =>
      Exact(layout,k,1n+index,bins,expected)>

def row_measure(+prior: Nat,+forced: Nat,picked: Maybe<&2,Nat>,+wanted: Nat) ->
  {Choices.extension(prior,forced,picked,wanted) == Laws.measure(Laws.with_row(forced,prior,picked),wanted) : Nat}:
  match picked:
    case None{}: {==}
    case Some{cells}: {==}

def next_at(+slots: Nat,+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+layout: Assembly.Layout,
  +before: Assembly.Bins,mass: Maybe<&2,Nat>,+wanted: Nat,within: {Nat.is_le(1n+wanted,slots) == True{} : Bool},
  accurate: Laws.Tracked(layout,slots,before,mass)) ->
  {Members.multiplicity(Laws.appended(masks,word,layout),Assembly.bucket(Laws.next(slots,limit,masks,before),wanted)) ==
    Laws.measure(Laws.add_row(Row.forced_count(masks),mass,Choices.choice(limit,masks,word)),wanted) : Nat}:
  match mass:
    case None{}: Members.codec_roof_assembly_missing_bucket(Assembly.bits(Row.width(masks),word),layout,wanted,slots,before,Assembly.options(limit,masks),
      within,Inl{accurate})
    case Some{+cells}:
      +force = Row.forced_count(masks)
      +choice = Choices.choice(limit,masks,word)
      +actual = Members.multiplicity(Laws.appended(masks,word,layout),Assembly.bucket(Laws.next(slots,limit,masks,before),wanted))
      Equal.trans(Nat,actual,Choices.extension(cells,force,choice,wanted),Laws.measure(Laws.with_row(force,cells,choice),wanted),
        Choices.codec_roof_assembly_classified_bucket(limit,masks,word,layout,wanted,slots,before,cells,within,accurate),
        row_measure(cells,force,choice,wanted))

def next_exact(+slots: Nat,+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+layout: Assembly.Layout,
  +before: Assembly.Bins,+mass: Maybe<&2,Nat>,left: Nat,+index: Nat,
  +bound: {Nat.is_le(Nat.add(left,index),slots) == True{} : Bool},+accurate: Laws.Tracked(layout,slots,before,mass)) ->
  Exact(Laws.appended(masks,word,layout),left,index,Laws.next(slots,limit,masks,before),
    Laws.add_row(Row.forced_count(masks),mass,Choices.choice(limit,masks,word))):
  match left:
    case 0n: Unit{}
    case 1n++k:
      (next_at(slots,limit,masks,word,layout,before,mass,index,LowerProof.index_fits(index,k,slots,bound),accurate),
        next_exact(slots,limit,masks,word,layout,before,mass,k,1n+index,LowerProof.remaining_fits(index,k,slots,bound),accurate))

def series_none_step(+layout: Assembly.Layout,+left: Nat,+index: Nat,+bins: Assembly.Bins,
  series: Exact(layout,1n+left,index,bins,None{}),
  resume: Exact(layout,left,1n+index,bins,None{}) -> Members.NoSource(layout,left,1n+index,bins)) ->
  Members.NoSource(layout,1n+left,index,bins):
  (zero,rest) = series
  (zero,resume(rest))

def series_none(+layout: Assembly.Layout,left: Nat,+index: Nat,+bins: Assembly.Bins,series: Exact(layout,left,index,bins,None{})) ->
  Members.NoSource(layout,left,index,bins):
  match left:
    case 0n: Unit{}
    case 1n++k: series_none_step(layout,k,index,bins,series,rest => series_none(layout,k,1n+index,bins,rest))

def after_step(+layout: Assembly.Layout,+left: Nat,+index: Nat,+bins: Assembly.Bins,+total: Nat,
  below: {Nat.is_lt(total,index) == True{} : Bool},series: Exact(layout,1n+left,index,bins,Some{total}),
  resume: Exact(layout,left,1n+index,bins,Some{total}) -> Members.NoSource(layout,left,1n+index,bins)) ->
  Members.NoSource(layout,1n+left,index,bins):
  (exact,rest) = series
  +v = Members.multiplicity(layout,Assembly.bucket(bins,index))
  +ok = Nat.is_eq(total,index)
  (Equal.trans(Nat,v,Board.size(ok),0n,exact,Equal.cong(Bool,Nat,Board.size,ok,False{},ChoiceProof.forward_miss(total,index,below))),
    resume(rest))

def after(+layout: Assembly.Layout,left: Nat,+index: Nat,+bins: Assembly.Bins,+total: Nat,
  +below: {Nat.is_lt(total,index) == True{} : Bool},series: Exact(layout,left,index,bins,Some{total})) ->
  Members.NoSource(layout,left,index,bins):
  match left:
    case 0n: Unit{}
    case 1n++k: after_step(layout,k,index,bins,total,below,series,
      rest => after(layout,k,1n+index,bins,total,ChoiceProof.lt_step(total,index,below),rest))

def successor_is_strict(a: Nat,b: Nat,within: {Nat.is_le(1n+a,b) == True{} : Bool}) -> {Nat.is_lt(a,b) == True{} : Bool}:
  match a b:
    case 0n 0n: within
    case 0n 1n+k: {==}
    case 1n+k 0n: within
    case 1n+k 1n+j: successor_is_strict(k,j,within)

def before_step(+layout: Assembly.Layout,+left: Nat,+index: Nat,+bins: Assembly.Bins,+total: Nat,
  bound: {Nat.is_le(1n+Nat.add(left,index),total) == True{} : Bool},series: Exact(layout,1n+left,index,bins,Some{total}),
  resume: Exact(layout,left,1n+index,bins,Some{total}) -> Members.NoSource(layout,left,1n+index,bins)) ->
  Members.NoSource(layout,1n+left,index,bins):
  (exact,rest) = series
  +v = Members.multiplicity(layout,Assembly.bucket(bins,index))
  +ok = Nat.is_eq(total,index)
  +small = LowerProof.index_fits(index,left,total,bound)
  (Equal.trans(Nat,v,Board.size(ok),0n,exact,Equal.cong(Bool,Nat,Board.size,ok,False{},
    ChoiceProof.reverse_miss(index,total,successor_is_strict(index,total,small)))),resume(rest))

def before_all(+layout: Assembly.Layout,left: Nat,+index: Nat,+bins: Assembly.Bins,+total: Nat,
  +bound: {Nat.is_le(Nat.add(left,index),total) == True{} : Bool},series: Exact(layout,left,index,bins,Some{total})) ->
  Members.NoSource(layout,left,index,bins):
  match left:
    case 0n: Unit{}
    case 1n++k: before_step(layout,k,index,bins,total,bound,series,
      rest => before_all(layout,k,1n+index,bins,total,LowerProof.remaining_fits(index,k,total,bound),rest))

def location_later(+index: Nat,+offset: Nat) -> {Nat.is_lt(index,Members.location(1n+offset,index)) == True{} : Bool}:
  +target = Members.location(1n+offset,index)
  +m : Nat = 1n+Nat.add(offset,index)
  +n : Nat = 1n+Nat.add(index,offset)
  +step = Equal.trans(Nat,target,m,n,MemberProof.location_add(1n+offset,index),
    Equal.cong(Nat,Nat,v => 1n+v,Nat.add(offset,index),Nat.add(index,offset),A.add_comm(offset,index)))
  Equal.trans(Bool,Nat.is_lt(index,target),Nat.is_lt(index,n),True{},
    Equal.cong(Nat,Bool,v => Nat.is_lt(index,v),target,n,step),ChoiceProof.lt_sum(index,offset))

def series_selected(+layout: Assembly.Layout,left: Nat,offset: Nat,+index: Nat,+bins: Assembly.Bins,
  fit: {Nat.is_le(1n+offset,left) == True{} : Bool},
  series: Exact(layout,left,index,bins,Some{Members.location(offset,index)})) ->
  Members.OneSource(layout,left,index,bins,offset):
  match left offset:
    case 0n _: A.false_true(fit)
    case 1n++k 0n:
      (exact,rest) = series
      +v = Members.multiplicity(layout,Assembly.bucket(bins,index))
      +hit = Nat.is_eq(index,index)
      (Equal.trans(Nat,v,Board.size(hit),1n,exact,Equal.cong(Bool,Nat,Board.size,hit,True{},ChoiceProof.eq_refl(index))),
        after(layout,k,1n+index,bins,index,ChoiceProof.lt_next(index),rest))
    case 1n++k 1n++j:
      (exact,rest) = series
      +v = Members.multiplicity(layout,Assembly.bucket(bins,index))
      +target = Members.location(1n+j,index)
      +hit = Nat.is_eq(target,index)
      (Equal.trans(Nat,v,Board.size(hit),0n,exact,
        Equal.cong(Bool,Nat,Board.size,hit,False{},ChoiceProof.reverse_miss(index,target,location_later(index,j)))),
        series_selected(layout,k,j,1n+index,bins,fit,rest))

def place_label(+layout: Assembly.Layout,+slots: Nat,+bins: Assembly.Bins,+a: Nat,+b: Nat,same: {a == b : Nat},
  proof: Exact(layout,slots,0n,bins,Some{a})) -> Exact(layout,slots,0n,bins,Some{b}):
  %same : Exact(layout,slots,0n,bins,Some{_})
  proof

def clipped_upper(n: Nat,slots: Nat,no: {Nat.is_le(1n+n,slots) == False{} : Bool}) ->
  {Nat.is_le(slots,n) == True{} : Bool}:
  match n slots:
    case 0n 0n: {==}
    case 1n+k 0n: {==}
    case 0n 1n+k:
      +yes = A.zero_le(k)
      +false = Equal.trans(Bool,False{},Nat.is_le(0n,k),True{},Equal.sym(Bool,Nat.is_le(0n,k),False{},no),yes)
      Empty.absurd({Nat.is_le(1n+k,0n) == True{} : Bool},A.false_true(false))
    case 1n+k 1n+j: clipped_upper(k,j,no)

def tracked_clip(+layout: Assembly.Layout,+slots: Nat,+bins: Assembly.Bins,+cells: Nat,inside: Bool,
  same: {Nat.is_le(1n+cells,slots) == inside : Bool},
  series: Exact(layout,slots,0n,bins,Some{cells})) -> Laws.Tracked(layout,slots,bins,Laws.clip_at(inside,cells)):
  match inside:
    case False{}:
      before_all(layout,slots,0n,bins,cells,
        A.le_left(slots,Nat.add(slots,0n),cells,Equal.sym(Nat,Nat.add(slots,0n),slots,A.add_zero(slots)),clipped_upper(cells,slots,same)),series)
    case True{}:
      series_selected(layout,slots,cells,0n,bins,same,
        place_label(layout,slots,bins,cells,Members.location(cells,0n),
          Equal.sym(Nat,Members.location(cells,0n),cells,MemberProof.location_zero(cells)),series))

def tracked(+layout: Assembly.Layout,+slots: Nat,+bins: Assembly.Bins,total: Maybe<&2,Nat>,
  series: Exact(layout,slots,0n,bins,total)) -> Laws.Tracked(layout,slots,bins,Laws.clip(slots,total)):
  match total:
    case None{}: series_none(layout,slots,0n,bins,series)
    case Some{+cells}: tracked_clip(layout,slots,bins,cells,Nat.is_le(1n+cells,slots),{==},series)

def Laws.codec_roof_assembly_advance_occurrences(slots,limit,masks,word,layout,before,mass,accurate):
  +after = Laws.next(slots,limit,masks,before)
  +population = Laws.add_row(Row.forced_count(masks),mass,Choices.choice(limit,masks,word))
  +fit = A.le_left(slots,Nat.add(slots,0n),slots,Equal.sym(Nat,Nat.add(slots,0n),slots,A.add_zero(slots)),A.le_refl(slots))
  tracked(Laws.appended(masks,word,layout),slots,after,population,
    next_exact(slots,limit,masks,word,layout,before,mass,slots,0n,fit,accurate))

def sweep(rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,words: Laws.Rows(rows,fixed),
  +before: Assembly.Bins,+layout: Assembly.Layout,+mass: Maybe<&2,Nat>,proof: Laws.Tracked(layout,slots,before,mass)) ->
  Laws.Occurrences(Laws.fold_target(rows,slots,limit,fixed,words,Laws.Target{layout,mass}),slots,
    Assembly.assemble(rows,limit,slots,fixed,before)):
  match rows:
    case 0n: proof
    case 1n++k:
      (+word,+rest) = words
      +masks = Row.constraints(k,fixed)
      sweep(k,slots,limit,fixed,rest,Laws.next(slots,limit,masks,before),Laws.appended(masks,word,layout),
        Laws.advance_total(slots,limit,masks,word,mass),
        Laws.codec_roof_assembly_advance_occurrences(slots,limit,masks,word,layout,before,mass,proof))

def Laws.codec_roof_assembly_sweep_occurrences(rows,tail,limit,fixed,words):
  sweep(rows,1n+tail,limit,fixed,words,Assembly.Seed{},Assembly.Ground{},Some{0n},
    Choices.codec_roof_assembly_seed_occurrences(Assembly.Ground{},tail))

def none_at(+layout: Assembly.Layout,left: Nat,offset: Nat,+index: Nat,+bins: Assembly.Bins,
  fit: {Nat.is_le(1n+offset,left) == True{} : Bool},proof: Members.NoSource(layout,left,index,bins)) ->
  {Members.multiplicity(layout,Assembly.bucket(bins,Members.location(offset,index))) == 0n : Nat}:
  match left offset:
    case 0n j:
      Empty.absurd({Members.multiplicity(layout,Assembly.bucket(bins,Members.location(j,index))) == 0n : Nat},A.false_true(fit))
    case 1n+k 0n:
      (exact,_) = proof
      exact
    case 1n++k 1n++j:
      (_,rest) = proof
      none_at(layout,k,j,1n+index,bins,fit,rest)

def one_at(+layout: Assembly.Layout,left: Nat,offset: Nat,source: Nat,+index: Nat,+bins: Assembly.Bins,
  fit: {Nat.is_le(1n+offset,left) == True{} : Bool},proof: Members.OneSource(layout,left,index,bins,source)) ->
  {Members.multiplicity(layout,Assembly.bucket(bins,Members.location(offset,index))) ==
    Board.size(Nat.is_eq(Members.location(source,index),Members.location(offset,index))) : Nat}:
  match left offset source:
    case 0n j k:
      Empty.absurd({Members.multiplicity(layout,Assembly.bucket(bins,Members.location(j,index))) ==
        Board.size(Nat.is_eq(Members.location(k,index),Members.location(j,index))) : Nat},proof)
    case 1n+k 0n 0n:
      (exact,_) = proof
      +hit = Nat.is_eq(index,index)
      Equal.trans(Nat,Members.multiplicity(layout,Assembly.bucket(bins,index)),1n,Board.size(hit),exact,
        Equal.cong(Bool,Nat,Board.size,True{},hit,Equal.sym(Bool,hit,True{},ChoiceProof.eq_refl(index))))
    case 1n++k 1n++j 0n:
      (_,rest) = proof
      +target = Members.location(1n+j,index)
      +hit = Nat.is_eq(index,target)
      Equal.trans(Nat,Members.multiplicity(layout,Assembly.bucket(bins,target)),0n,Board.size(hit),
        none_at(layout,k,j,1n+index,bins,fit,rest),
        Equal.cong(Bool,Nat,Board.size,False{},hit,Equal.sym(Bool,hit,False{},ChoiceProof.forward_miss(index,target,location_later(index,j)))))
    case 1n+k 0n 1n++j:
      (exact,_) = proof
      +src = Members.location(1n+j,index)
      +hit = Nat.is_eq(src,index)
      Equal.trans(Nat,Members.multiplicity(layout,Assembly.bucket(bins,index)),0n,Board.size(hit),exact,
        Equal.cong(Bool,Nat,Board.size,False{},hit,Equal.sym(Bool,hit,False{},ChoiceProof.reverse_miss(index,src,location_later(index,j)))))
    case 1n++k 1n++j 1n++n:
      (_,rest) = proof
      one_at(layout,k,j,n,1n+index,bins,fit,rest)

def measure_at(+layout: Assembly.Layout,+slots: Nat,+bins: Assembly.Bins,total: Maybe<&2,Nat>,+wanted: Nat,
  fit: {Nat.is_le(1n+wanted,slots) == True{} : Bool},proof: Laws.Tracked(layout,slots,bins,total)) ->
  {Members.multiplicity(layout,Assembly.bucket(bins,Members.location(wanted,0n))) == Laws.measure(total,wanted) : Nat}:
  match total:
    case None{}: none_at(layout,slots,wanted,0n,bins,fit,proof)
    case Some{+src}:
      +here = Members.location(wanted,0n)
      +there = Members.location(src,0n)
      +seen = Board.size(Nat.is_eq(there,here))
      +expected = Board.size(Nat.is_eq(src,wanted))
      Equal.trans(Nat,Members.multiplicity(layout,Assembly.bucket(bins,here)),seen,expected,
        one_at(layout,slots,wanted,src,0n,bins,fit,proof),
        Equal.trans(Nat,seen,Board.size(Nat.is_eq(src,here)),expected,
          Equal.cong(Nat,Nat,n => Board.size(Nat.is_eq(n,here)),there,src,MemberProof.location_zero(src)),
          Equal.cong(Nat,Nat,n => Board.size(Nat.is_eq(src,n)),here,wanted,MemberProof.location_zero(wanted))))

def inspect_bucket(target: Laws.Target,+slots: Nat,+bins: Assembly.Bins,+wanted: Nat,
  fit: {Nat.is_le(1n+wanted,slots) == True{} : Bool},proof: Laws.Occurrences(target,slots,bins)) ->
  Laws.AtBucket(target,bins,wanted):
  Laws.Target{+layout,+total} = target
  +spot = Members.location(wanted,0n)
  +result = Laws.measure(total,wanted)
  Equal.trans(Nat,Members.multiplicity(layout,Assembly.bucket(bins,wanted)),Members.multiplicity(layout,Assembly.bucket(bins,spot)),result,
    Equal.cong(Nat,Nat,n => Members.multiplicity(layout,Assembly.bucket(bins,n)),wanted,spot,
      Equal.sym(Nat,spot,wanted,MemberProof.location_zero(wanted))),
    measure_at(layout,slots,bins,total,wanted,fit,proof))

def Laws.codec_roof_assembly_sweep_at_bucket(rows,tail,limit,fixed,words,wanted,within):
  inspect_bucket(Laws.inspected(rows,1n+tail,limit,fixed,words),1n+tail,Assembly.assemble(rows,limit,1n+tail,fixed,Assembly.Seed{}),
    wanted,within,Laws.codec_roof_assembly_sweep_occurrences(rows,tail,limit,fixed,words))
