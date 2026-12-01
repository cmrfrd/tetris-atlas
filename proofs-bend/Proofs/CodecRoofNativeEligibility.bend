import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyChoices.bend as ChoiceProof
import ./CodecRoofAssemblySweep.bend as SweepProof
import ./CodecRoofAssemblySweepLaws.bend as Sweep
import ./CodecRoofAssemblyChoicesLaws.bend as Choices
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofNativeRows.bend as NativeProof
import ./CodecRoofNativeRowsLaws.bend as Native
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofPrefix.bend as PrefixProof
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofNativeEligibilityLaws.bend as Laws

def zero_succ(+n: Nat,absurd: {0n == 1n+n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,v => Nat.is_lt(0n,v),0n,1n+n,absurd))

def width_tail(+fixed: +List<Count.Fixed>,+columns: +List<U32>,
  both: {1n+Native.fixed_width(fixed) == 1n+List.length(&2,U32,columns) : Nat}) -> Laws.SameWidth(fixed,columns):
  Equal.cong(Nat,Nat,A.predecessor,1n+Native.fixed_width(fixed),1n+List.length(&2,U32,columns),both)

def step(need: Bool,ban: Bool,bit: Bool,rest: Maybe<&2,Nat>) -> Maybe<&2,Nat>:
  match need ban bit:
    case False{} False{} False{}: rest
    case False{} False{} True{}: Members.increment(rest)
    case False{} True{} False{}: rest
    case True{} False{} True{}: rest
    case _ _ _: None{}

def step_read(+tail: +List<Row.Cell>,need: Bool,ban: Bool,bit: Bool,+word: Word(Row.width(tail))) ->
  {Members.pick_from(Con{Row.mask(need,ban),tail},WCon{bit,word}) ==
    step(need,ban,bit,Members.pick_from(tail,word)) : Maybe<&2,Nat>}:
  match need ban bit:
    case False{} False{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} True{} True{}: {==}
    case True{} False{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def step_found(need: Bool,ban: Bool,bit: Bool,rest: Maybe<&2,Nat>) ->
  {Laws.found(step(need,ban,bit,rest)) == Bool.and(PrefixProof.compatible(bit,need,ban),Laws.found(rest)) : Bool}:
  match need ban bit rest:
    case False{} False{} False{} _: {==}
    case False{} False{} True{} None{}: {==}
    case False{} False{} True{} Some{_}: {==}
    case False{} True{} False{} _: {==}
    case False{} True{} True{} _: {==}
    case True{} False{} False{} _: {==}
    case True{} False{} True{} _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} _: {==}

def mask_head(+row: Nat,+bits: U32,+ones: U32,+zeros: U32,+rest: +List<Count.Fixed>,+tail: +List<U32>,
  +in_word: {Nat.is_lt(row,32n) == True{} : Bool},
  agree: {Laws.found(Members.pick_from(Row.constraints(row,rest),Native.word(row,rest,tail))) == Laws.matches(row,rest,tail) : Bool}) ->
  {Laws.found(Members.pick_from(Row.constraints(row,Con{Count.Fixed{ones,zeros},rest}),Native.word(row,Con{Count.Fixed{ones,zeros},rest},Con{bits,tail}))) ==
    Laws.matches(row,Con{Count.Fixed{ones,zeros},rest},Con{bits,tail}) : Bool}:
  +mask = U32.shln(1,row)
  +old_yes = U32.is_ne(U32.and(ones,mask),0)
  +old_no = U32.is_ne(U32.and(zeros,mask),0)
  +yes = Cells.cell(ones,row)
  +no = Cells.cell(zeros,row)
  +cell = Cells.cell(bits,row)
  +masks = Row.constraints(row,rest)
  +word = Native.word(row,rest,tail)
  +rest_pick = Members.pick_from(masks,word)
  +whole = Members.pick_from(Con{Row.mask(old_yes,old_no),masks},WCon{cell,word})
  +prior = step(old_yes,old_no,cell,rest_pick)
  +shift = step(yes,old_no,cell,rest_pick)
  +after = step(yes,no,cell,rest_pick)
  +gate = Prefix.cell_fits(bits,ones,zeros,row)
  +converted = Equal.trans(Maybe<&2,Nat>,whole,prior,after,step_read(masks,old_yes,old_no,cell,word),
    Equal.trans(Maybe<&2,Nat>,prior,shift,after,
      Equal.cong(Bool,Maybe<&2,Nat>,v => step(v,old_no,cell,rest_pick),old_yes,yes,PrefixProof.present(ones,row,in_word)),
      Equal.cong(Bool,Maybe<&2,Nat>,v => step(yes,v,cell,rest_pick),old_no,no,PrefixProof.present(zeros,row,in_word))))
  Equal.trans(Bool,Laws.found(whole),Laws.found(after),Bool.and(gate,Laws.matches(row,rest,tail)),
    Equal.cong(Maybe<&2,Nat>,Bool,Laws.found,whole,after,converted),
    Equal.trans(Bool,Laws.found(after),Bool.and(gate,Laws.found(rest_pick)),Bool.and(gate,Laws.matches(row,rest,tail)),
      step_found(yes,no,cell,rest_pick),
      Equal.cong(Bool,Bool,v => Bool.and(gate,v),Laws.found(rest_pick),Laws.matches(row,rest,tail),agree)))

def Laws.codec_roof_native_row_mask_exact(row,fixed,columns,in_word,same_width):
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,tail}:
      Empty.absurd({True{} == False{} : Bool},zero_succ(List.length(&2,U32,tail),same_width))
    case Con{Count.Fixed{+ones,+zeros},+rest} Nil{}:
      +head : Count.Fixed = Count.Fixed{ones,zeros}
      +width = Native.fixed_width(rest)
      Empty.absurd({Laws.found(Members.pick_from(Row.constraints(row,Con{head,rest}),Native.word(row,Con{head,rest},[]))) == False{} : Bool},
        zero_succ(width,Equal.sym(Nat,1n+width,0n,same_width)))
    case Con{Count.Fixed{+ones,+zeros},+rest} Con{+bits,+tail}:
      mask_head(row,bits,ones,zeros,rest,tail,in_word,Laws.codec_roof_native_row_mask_exact(row,rest,tail,in_word,width_tail(rest,tail,same_width)))

def sum_cell(flag: Bool,+width: Nat,+word: Word(width),+cells: Nat,
  same: {Cells.count(width,word) == cells : Nat}) ->
  {Cells.count(1n+width,WCon{flag,word}) == Nat.add(Bool.pick(Nat,flag,1n,0n),cells) : Nat}:
  match flag:
    case False{}: same
    case True{}: Equal.cong(Nat,Nat,n => 1n+n,Cells.count(width,word),cells,same)

def Laws.codec_roof_native_row_population_exact(row,fixed,columns,same_width):
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{+bits,+tail}:
      Empty.absurd({0n == Laws.row_cells(row,Con{bits,tail}) : Nat},zero_succ(List.length(&2,U32,tail),same_width))
    case Con{Count.Fixed{+ones,+zeros},+rest} Nil{}:
      +head : Count.Fixed = Count.Fixed{ones,zeros}
      +width = Native.fixed_width(rest)
      Empty.absurd({Cells.count(Row.width(Row.constraints(row,Con{head,rest})),Native.word(row,Con{head,rest},[])) == 0n : Nat},
        zero_succ(width,Equal.sym(Nat,1n+width,0n,same_width)))
    case Con{Count.Fixed{_,_},+rest} Con{bits,+tail}:
      sum_cell(Cells.cell(bits,row),Row.width(Row.constraints(row,rest)),Native.word(row,rest,tail),Laws.row_cells(row,tail),
        Laws.codec_roof_native_row_population_exact(row,rest,tail,width_tail(rest,tail,same_width)))

def population_kept(legal: Bool,+forced: Nat,+picked: Nat) ->
  {Laws.population(forced,Choices.keep(legal,picked)) == Choices.keep(legal,Nat.add(forced,picked)) : Maybe<&2,Nat>}:
  match legal:
    case False{}: {==}
    case True{}: {==}

def choice_cells(choice: Maybe<&2,Nat>) -> Nat:
  match choice:
    case None{}: 0n
    case Some{n}: n

def evaluated(+limit: Nat,+forced: Nat,pick: Maybe<&2,Nat>,+native: Nat,+fits: Bool,
  +agree: {Laws.found(pick) == fits : Bool},
  counted: {Laws.population(forced,pick) == Choices.keep(Laws.found(pick),native) : Maybe<&2,Nat>}) ->
  {Laws.population(forced,Choices.permitted(limit,forced,pick)) == Choices.keep(Bool.and(fits,Laws.proper(limit,native)),native) : Maybe<&2,Nat>}:
  match pick:
    case None{}:
      Equal.cong(Bool,Maybe<&2,Nat>,valid => Choices.keep(Bool.and(valid,Laws.proper(limit,native)),native),False{},fits,agree)
    case Some{+picked}:
      +pop = Nat.add(forced,picked)
      +same = Equal.cong(Maybe<&2,Nat>,Nat,choice_cells,Some{pop},Some{native},counted)
      Equal.trans(Maybe<&2,Nat>,Laws.population(forced,Choices.keep(Count.allowed(limit,forced,picked),picked)),
        Choices.keep(Laws.proper(limit,pop),pop),Choices.keep(Bool.and(fits,Laws.proper(limit,native)),native),
        population_kept(Count.allowed(limit,forced,picked),forced,picked),
        Equal.trans(Maybe<&2,Nat>,Choices.keep(Laws.proper(limit,pop),pop),Choices.keep(Laws.proper(limit,native),native),
          Choices.keep(Bool.and(fits,Laws.proper(limit,native)),native),
          Equal.cong(Nat,Maybe<&2,Nat>,n => Choices.keep(Laws.proper(limit,n),n),pop,native,same),
          Equal.cong(Bool,Maybe<&2,Nat>,valid => Choices.keep(Bool.and(valid,Laws.proper(limit,native)),native),True{},fits,agree)))

def picked_population(+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),pick: Maybe<&2,Nat>,+native: Nat,
  same: {Members.pick_from(masks,word) == pick : Maybe<&2,Nat>},
  physical: {Cells.count(Row.width(masks),word) == native : Nat}) ->
  {Laws.population(Row.forced_count(masks),pick) == Choices.keep(Laws.found(pick),native) : Maybe<&2,Nat>}:
  match pick:
    case None{}: {==}
    case Some{+q}:
      +opt = Members.pick_from(masks,word)
      +head = Row.follows(masks,q,word)
      +tries = Members.population_matches(opt,q)
      +accepted = Equal.trans(Bool,head,tries,True{},Members.codec_roof_assembly_population_from_bits(masks,word,q),
        Equal.trans(Bool,tries,Nat.is_eq(q,q),True{},
          Equal.cong(Maybe<&2,Nat>,Bool,v => Members.population_matches(v,q),opt,Some{q},same),ChoiceProof.eq_refl(q)))
      +cells = Cells.count(Row.width(masks),word)
      +total = Nat.add(Row.forced_count(masks),q)
      +exact = Row.codec_roof_physical_row_occupancy(masks,q,word,accepted)
      Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},total,native,
        Equal.trans(Nat,total,cells,native,Equal.sym(Nat,cells,total,exact),physical))

def Laws.codec_roof_native_row_eligibility_exact(limit,row,fixed,columns,in_word,same_width):
  +masks = Row.constraints(row,fixed)
  +word = Native.word(row,fixed,columns)
  +pick = Members.pick_from(masks,word)
  +population = Laws.row_cells(row,columns)
  evaluated(limit,Row.forced_count(masks),pick,population,Laws.matches(row,fixed,columns),
    Laws.codec_roof_native_row_mask_exact(row,fixed,columns,in_word,same_width),
    picked_population(masks,word,pick,population,{==},Laws.codec_roof_native_row_population_exact(row,fixed,columns,same_width)))

def empty_masks(+fixed: +List<Count.Fixed>,+columns: +List<U32>,same_width: Laws.SameWidth(fixed,columns)) ->
  {Laws.column_masks(0n,fixed,columns) == True{} : Bool}:
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,tail}: Empty.absurd({False{} == True{} : Bool},zero_succ(List.length(&2,U32,tail),same_width))
    case Con{Count.Fixed{_,_},+rest} Nil{}:
      +width = Native.fixed_width(rest)
      Empty.absurd({False{} == True{} : Bool},zero_succ(width,Equal.sym(Nat,1n+width,0n,same_width)))
    case Con{Count.Fixed{_,_},rest} Con{_,tail}: empty_masks(rest,tail,width_tail(rest,tail,same_width))

def and_shuffle(a: Bool,b: Bool,+c: Bool,d: Bool) ->
  {Bool.and(Bool.and(a,b),Bool.and(c,d)) == Bool.and(Bool.and(a,c),Bool.and(b,d)) : Bool}:
  match a b:
    case False{} _: {==}
    case True{} False{}: Equal.sym(Bool,Bool.and(c,False{}),False{},PrefixProof.and_false(c))
    case True{} True{}: {==}

def split_mask_step(+old: Bool,+at: Bool,+whole: Bool,+low: Bool,+same_row: Bool,
  agree: {whole == Bool.and(low,same_row) : Bool}) ->
  {Bool.and(Bool.and(old,at),whole) == Bool.and(Bool.and(old,low),Bool.and(at,same_row)) : Bool}:
  Equal.trans(Bool,Bool.and(Bool.and(old,at),whole),Bool.and(Bool.and(old,at),Bool.and(low,same_row)),
    Bool.and(Bool.and(old,low),Bool.and(at,same_row)),
    Equal.cong(Bool,Bool,v => Bool.and(Bool.and(old,at),v),whole,Bool.and(low,same_row),agree),
    and_shuffle(old,at,low,same_row))

def last_row(+row: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,same_width: Laws.SameWidth(fixed,columns)) ->
  {Laws.column_masks(1n+row,fixed,columns) == Bool.and(Laws.column_masks(row,fixed,columns),Laws.matches(row,fixed,columns)) : Bool}:
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: {==}
    case Con{Count.Fixed{_,_},_} Nil{}: {==}
    case Con{Count.Fixed{+ones,+zeros},+rest} Con{+bits,+tail}:
      split_mask_step(Prefix.low_rows(row,bits,ones,zeros),Prefix.cell_fits(bits,ones,zeros,row),
        Laws.column_masks(1n+row,rest,tail),Laws.column_masks(row,rest,tail),Laws.matches(row,rest,tail),
        last_row(row,rest,tail,width_tail(rest,tail,same_width)))

def Laws.codec_roof_native_lower_masks_exact(rows,fixed,columns,same_width):
  match rows:
    case 0n: empty_masks(fixed,columns,same_width)
    case 1n++k:
      +col = Laws.column_masks(k,fixed,columns)
      +row = Laws.row_masks(k,fixed,columns)
      +fits = Laws.matches(k,fixed,columns)
      Equal.trans(Bool,Laws.column_masks(1n+k,fixed,columns),Bool.and(col,fits),Bool.and(row,fits),
        last_row(k,fixed,columns,same_width),Equal.cong(Bool,Bool,v => Bool.and(v,fits),col,row,
          Laws.codec_roof_native_lower_masks_exact(k,fixed,columns,same_width)))

def direct_append(+slots: Nat,+forced: Nat,prior: Maybe<&2,Nat>,picked: Maybe<&2,Nat>) ->
  {Sweep.clip(slots,Sweep.add_row(forced,prior,picked)) == Laws.append_population(slots,prior,Laws.population(forced,picked)) : Maybe<&2,Nat>}:
  match prior picked:
    case None{} None{}: {==}
    case None{} Some{_}: {==}
    case Some{_} None{}: {==}
    case Some{_} Some{_}: {==}

def direct_one(+slots: Nat,+limit: Nat,+row: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+prior: Maybe<&2,Nat>,
  in_word: {Nat.is_lt(row,32n) == True{} : Bool},same_width: Laws.SameWidth(fixed,columns)) ->
  {Sweep.advance_total(slots,limit,Row.constraints(row,fixed),Native.word(row,fixed,columns),prior) ==
    Laws.append_population(slots,prior,Laws.evaluate(limit,row,fixed,columns)) : Maybe<&2,Nat>}:
  +masks = Row.constraints(row,fixed)
  +word = Native.word(row,fixed,columns)
  +force = Row.forced_count(masks)
  +pick = Choices.choice(limit,masks,word)
  +a = Laws.population(force,pick)
  +b = Laws.evaluate(limit,row,fixed,columns)
  Equal.trans(Maybe<&2,Nat>,Sweep.advance_total(slots,limit,masks,word,prior),Laws.append_population(slots,prior,a),
    Laws.append_population(slots,prior,b),direct_append(slots,force,prior,pick),
    Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,v => Laws.append_population(slots,prior,v),a,b,
      Laws.codec_roof_native_row_eligibility_exact(limit,row,fixed,columns,in_word,same_width)))

def native_fold(rows: Nat,+slots: Nat,+limit: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>,+layout: Assembly.Layout,
  +mass: Maybe<&2,Nat>,+fit: {Nat.is_le(rows,32n) == True{} : Bool},+same_width: Laws.SameWidth(fixed,columns)) ->
  {Laws.total(Sweep.fold_target(rows,slots,limit,fixed,Native.words(rows,fixed,columns),Sweep.Target{layout,mass})) ==
    Laws.lower_total(rows,slots,limit,fixed,columns,mass) : Maybe<&2,Nat>}:
  match rows:
    case 0n: {==}
    case 1n++k:
      +masks = Row.constraints(k,fixed)
      +word = Native.word(k,fixed,columns)
      +new = Sweep.appended(masks,word,layout)
      +a = Sweep.advance_total(slots,limit,masks,word,mass)
      +b = Laws.append_population(slots,mass,Laws.evaluate(limit,k,fixed,columns))
      +short = A.le_trans(k,1n+k,32n,A.le_step(k,k,A.le_refl(k)),fit)
      Equal.trans(Maybe<&2,Nat>,Laws.total(Sweep.fold_target(k,slots,limit,fixed,Native.words(k,fixed,columns),Sweep.Target{new,a})),
        Laws.lower_total(k,slots,limit,fixed,columns,a),Laws.lower_total(k,slots,limit,fixed,columns,b),
        native_fold(k,slots,limit,fixed,columns,new,a,short,same_width),
        Equal.cong(Maybe<&2,Nat>,Maybe<&2,Nat>,v => Laws.lower_total(k,slots,limit,fixed,columns,v),a,b,
          direct_one(slots,limit,k,fixed,columns,mass,SweepProof.successor_is_strict(k,32n,fit),same_width)))

def Laws.codec_roof_native_lower_total_exact(rows,slots,limit,fixed,columns,native,same_width):
  native_fold(rows,slots,limit,fixed,columns,Assembly.Ground{},Some{0n},native,same_width)

def observed_bucket(target: Sweep.Target,+bins: Assembly.Bins,+wanted: Nat,proof: Sweep.AtBucket(target,bins,wanted)) ->
  {Members.multiplicity(Laws.layout(target),Assembly.bucket(bins,wanted)) == Sweep.measure(Laws.total(target),wanted) : Nat}:
  Sweep.Target{_,_} = target
  proof

def Laws.codec_roof_native_lower_eligibility_at_bucket(rows,tail,limit,fixed,columns,wanted,native,same_width,within):
  +slots : Nat = 1n+tail
  +target = Sweep.inspected(rows,slots,limit,fixed,Native.words(rows,fixed,columns))
  +bins = Assembly.assemble(rows,limit,slots,fixed,Assembly.Seed{})
  +a = Laws.total(target)
  +b = Laws.lower_total(rows,slots,limit,fixed,columns,Some{0n})
  Equal.trans(Nat,Members.multiplicity(Laws.layout(target),Assembly.bucket(bins,wanted)),Sweep.measure(a,wanted),Sweep.measure(b,wanted),
    observed_bucket(target,bins,wanted,Native.codec_roof_native_lower_occurrences(rows,tail,limit,fixed,columns,wanted,within)),
    Equal.cong(Maybe<&2,Nat>,Nat,v => Sweep.measure(v,wanted),a,b,
      Laws.codec_roof_native_lower_total_exact(rows,slots,limit,fixed,columns,native,same_width)))

def split_prefix_masks(+cut: Nat,+fixed: +List<Count.Fixed>,+columns: +List<U32>) ->
  {Prefix.matches_board(columns,fixed) == Bool.and(Laws.column_masks(cut,fixed,columns),Laws.upper_masks(cut,fixed,columns)) : Bool}:
  match fixed columns:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}: {==}
    case Con{Count.Fixed{_,_},_} Nil{}: {==}
    case Con{Count.Fixed{+ones,+zeros},+rest} Con{+bits,+tail}:
      +low = Prefix.low_rows(cut,bits,ones,zeros)
      +high = Upper.matches(U32.shrn(bits,cut),U32.shrn(ones,cut),U32.shrn(zeros,cut))
      +rest_low = Laws.column_masks(cut,rest,tail)
      +rest_high = Laws.upper_masks(cut,rest,tail)
      +both = Upper.matches(bits,ones,zeros)
      +remain = Prefix.matches_board(tail,rest)
      +changed = Bool.and(Bool.and(low,high),Bool.and(rest_low,rest_high))
      +target = Bool.and(Bool.and(low,rest_low),Bool.and(high,rest_high))
      Equal.trans(Bool,Bool.and(both,remain),changed,target,
        Equal.trans(Bool,Bool.and(both,remain),Bool.and(Bool.and(low,high),remain),changed,
          Equal.cong(Bool,Bool,v => Bool.and(v,remain),both,Bool.and(low,high),Prefix.codec_roof_prefix_mask_bands(cut,bits,ones,zeros)),
          Equal.cong(Bool,Bool,v => Bool.and(Bool.and(low,high),v),remain,Bool.and(rest_low,rest_high),split_prefix_masks(cut,rest,tail))),
        and_shuffle(low,high,rest_low,rest_high))

def Laws.codec_roof_native_prefix_band_masks(cut,width,prefix,columns):
  +fixed = Upper.masks(width,prefix)
  +seen = Prefix.observed(width,prefix,columns)
  +matched = Prefix.matches_board(columns,fixed)
  Equal.trans(Bool,seen,matched,Bool.and(Laws.column_masks(cut,fixed,columns),Laws.upper_masks(cut,fixed,columns)),
    Equal.sym(Bool,matched,seen,Prefix.codec_roof_prefix_board_exact(width,prefix,columns)),
    split_prefix_masks(cut,fixed,columns))
