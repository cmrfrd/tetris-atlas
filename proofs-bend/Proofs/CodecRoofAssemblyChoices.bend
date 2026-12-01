import Base
import ../Tetris/BoardCodec.bend as Board
import ../Tetris/CodecRoofCount.bend as Count
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofAssemblyMembers.bend as MembersProof
import ./CodecRoofAssemblyMembersLaws.bend as Members
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofAssemblyChoicesLaws.bend as Laws

def eq_refl(n: Nat) -> {Nat.is_eq(n,n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: eq_refl(k)

def forward_miss(a: Nat,b: Nat,proof: {Nat.is_lt(a,b) == True{} : Bool}) -> {Nat.is_eq(a,b) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(proof))
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: forward_miss(k,j,proof)

def reverse_miss(a: Nat,b: Nat,proof: {Nat.is_lt(a,b) == True{} : Bool}) -> {Nat.is_eq(b,a) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(proof))
    case 0n 1n+k: {==}
    case 1n+k 0n: {==}
    case 1n+k 1n+j: reverse_miss(k,j,proof)

def lt_step(+a: Nat,b: Nat,proof: {Nat.is_lt(a,b) == True{} : Bool}) -> {Nat.is_lt(a,1n+b) == True{} : Bool}:
  match a b:
    case 0n _: {==}
    case 1n+k 0n: Empty.absurd({Nat.is_lt(k,0n) == True{} : Bool},A.false_true(proof))
    case 1n+k 1n+j: lt_step(k,j,proof)

def lt_next(n: Nat) -> {Nat.is_lt(n,1n+n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+k: lt_next(k)

def lt_sum(+a: Nat,b: Nat) -> {Nat.is_lt(a,1n+Nat.add(a,b)) == True{} : Bool}:
  match a:
    case 0n: {==}
    case 1n+k: lt_sum(k,b)

def keep_bound(legal: Bool,+picked: Nat,+free: Nat,fit: Members.FitsPick(Some{picked},free)) ->
  Members.FitsPick(Laws.keep(legal,picked),free):
  match legal:
    case False{}: Unit{}
    case True{}: fit

def permitted_bound(+limit: Nat,+forced: Nat,choice: Maybe<&2,Nat>,+free: Nat,fit: Members.FitsPick(choice,free)) ->
  Members.FitsPick(Laws.permitted(limit,forced,choice),free):
  match choice:
    case None{}: Unit{}
    case Some{+picked}: keep_bound(Count.allowed(limit,forced,picked),picked,free,fit)

def reject_proper(legal: Bool) -> {Members.selected(False{},legal) == 0n : Nat}:
  match legal:
    case False{}: {==}
    case True{}: {==}

def nat_eq(a: Nat,b: Nat,yes: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat},A.false_true(yes))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat},A.false_true(yes))
    case 1n++k 1n++j: Equal.cong(Nat,Nat,n => 1n+n,k,j,nat_eq(k,j,yes))

def keep_miss(legal: Bool,+observed: Nat,+picked: Nat,no: {Nat.is_eq(observed,picked) == False{} : Bool}) ->
  {Board.size(Members.population_matches(Laws.keep(legal,observed),picked)) == 0n : Nat}:
  match legal:
    case False{}: {==}
    case True{}: Equal.cong(Bool,Nat,Board.size,Nat.is_eq(observed,picked),False{},no)

def keep_hit(legal: Bool,+observed: Nat,+picked: Nat,yes: {Nat.is_eq(observed,picked) == True{} : Bool}) ->
  {Board.size(legal) == Board.size(Members.population_matches(Laws.keep(legal,observed),picked)) : Nat}:
  match legal:
    case False{}: {==}
    case True{}: Equal.cong(Bool,Nat,Board.size,True{},Nat.is_eq(observed,picked),Equal.sym(Bool,Nat.is_eq(observed,picked),True{},yes))

def hit_case(+limit: Nat,+forced: Nat,+observed: Nat,+picked: Nat,accepted: Bool,
  +exact: {Nat.is_eq(observed,picked) == accepted : Bool}) ->
  {Members.selected(accepted,Count.allowed(limit,forced,picked)) ==
    Board.size(Members.population_matches(Laws.permitted(limit,forced,Some{observed}),picked)) : Nat}:
  match accepted:
    case False{}:
      Equal.sym(Nat,Board.size(Members.population_matches(Laws.keep(Count.allowed(limit,forced,observed),observed),picked)),0n,
        keep_miss(Count.allowed(limit,forced,observed),observed,picked,exact))
    case True{}:
      +same = nat_eq(observed,picked,exact)
      Equal.trans(Nat,Board.size(Count.allowed(limit,forced,picked)),Board.size(Count.allowed(limit,forced,observed)),
        Board.size(Members.population_matches(Laws.keep(Count.allowed(limit,forced,observed),observed),picked)),
        Equal.cong(Nat,Nat,n => Board.size(Count.allowed(limit,forced,n)),picked,observed,Equal.sym(Nat,observed,picked,same)),
        keep_hit(Count.allowed(limit,forced,observed),observed,picked,exact))

def permitted_exact(+limit: Nat,+forced: Nat,choice: Maybe<&2,Nat>,+picked: Nat) ->
  {Members.selected(Members.population_matches(choice,picked),Count.allowed(limit,forced,picked)) ==
    Board.size(Members.population_matches(Laws.permitted(limit,forced,choice),picked)) : Nat}:
  match choice:
    case None{}: reject_proper(Count.allowed(limit,forced,picked))
    case Some{+observed}: hit_case(limit,forced,observed,picked,Nat.is_eq(observed,picked),{==})

def Laws.codec_roof_assembly_choice_group(limit,masks,word,picked):
  +n = Row.width(masks)
  +bits = Assembly.bits(n,word)
  +g = Assembly.group(limit,masks,picked)
  +selected = Members.pick_from(masks,word)
  +good = Count.allowed(limit,Row.forced_count(masks),picked)
  +orig = Row.follows(masks,picked,word)
  +lookup = Members.population_matches(selected,picked)
  +result = Board.size(Members.population_matches(Laws.choice(limit,masks,word),picked))
  Equal.trans(Nat,Members.from_group(bits,g),Members.selected(orig,good),result,
    Members.codec_roof_assembly_group_word_multiplicity(masks,picked,limit,word),
    Equal.trans(Nat,Members.selected(orig,good),Members.selected(lookup,good),result,
      Equal.cong(Bool,Nat,hit => Members.selected(hit,good),orig,lookup,
        Members.codec_roof_assembly_population_from_bits(masks,word,picked)),
      permitted_exact(limit,Row.forced_count(masks),selected,picked)))

def with_choice(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+picked: Nat,
  +expected: Maybe<&2,Nat>,selected: {Laws.choice(limit,masks,word) == expected : Maybe<&2,Nat>}) ->
  {Members.from_group(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,picked)) ==
    Board.size(Members.population_matches(expected,picked)) : Nat}:
  +bits = Assembly.bits(Row.width(masks),word)
  +group = Assembly.group(limit,masks,picked)
  +actual = Laws.choice(limit,masks,word)
  Equal.trans(Nat,Members.from_group(bits,group),Board.size(Members.population_matches(actual,picked)),Board.size(Members.population_matches(expected,picked)),
    Laws.codec_roof_assembly_choice_group(limit,masks,word,picked),
    Equal.cong(Maybe<&2,Nat>,Nat,opt => Board.size(Members.population_matches(opt,picked)),actual,expected,selected))

def no_copy(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+picked: Nat,
  +observed: Nat,selected: {Laws.choice(limit,masks,word) == Some{observed} : Maybe<&2,Nat>},
  miss: {Nat.is_eq(observed,picked) == False{} : Bool}) ->
  {Members.from_group(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,picked)) == 0n : Nat}:
  +bits = Assembly.bits(Row.width(masks),word)
  +hit = Nat.is_eq(observed,picked)
  Equal.trans(Nat,Members.from_group(bits,Assembly.group(limit,masks,picked)),Board.size(hit),0n,
    with_choice(limit,masks,word,picked,Some{observed},selected),Equal.cong(Bool,Nat,Board.size,hit,False{},miss))

def one_copy(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+picked: Nat,
  selected: {Laws.choice(limit,masks,word) == Some{picked} : Maybe<&2,Nat>}) ->
  {Members.from_group(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,picked)) == 1n : Nat}:
  +bits = Assembly.bits(Row.width(masks),word)
  +hit = Nat.is_eq(picked,picked)
  Equal.trans(Nat,Members.from_group(bits,Assembly.group(limit,masks,picked)),Board.size(hit),1n,
    with_choice(limit,masks,word,picked,Some{picked},selected),Equal.cong(Bool,Nat,Board.size,hit,True{},eq_refl(picked)))

def never(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),spare: Nat,+first: Nat,+before: +List<Assembly.Group>,
  +selected: {Laws.choice(limit,masks,word) == None{} : Maybe<&2,Nat>},
  prior: Members.NoRow(Assembly.bits(Row.width(masks),word),before)) ->
  Members.NoRow(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before)):
  match spare:
    case 0n: (with_choice(limit,masks,word,first,None{},selected),prior)
    case 1n++k:
      never(limit,masks,word,k,1n+first,Con{Assembly.group(limit,masks,first),before},selected,
        (with_choice(limit,masks,word,first,None{},selected),prior))

def skip_located(+word: +List<Bool>,+cells: Nat,+rows: Assembly.BitRows(),+before: +List<Assembly.Group>,+population: Nat,
  no: {Assembly.copies(word,rows) == 0n : Nat},prior: Laws.Located(word,before,population)) ->
  Laws.Located(word,Con{Assembly.Group{cells,rows},before},population):
  (+offset,once) = prior
  (1n+offset,(no,once))

def marked_skip(+word: +List<Bool>,group: Assembly.Group,+before: +List<Assembly.Group>,+population: Nat,
  no: {Members.from_group(word,group) == 0n : Nat},prior: Laws.Located(word,before,population)) ->
  Laws.Located(word,Con{group,before},population):
  match group:
    case Assembly.Group{cells,rows}: skip_located(word,cells,rows,before,population,no,prior)

def prepend_missed(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+first: Nat,+before: +List<Assembly.Group>,
  +picked: Nat,selected: {Laws.choice(limit,masks,word) == Some{picked} : Maybe<&2,Nat>},
  above: {Nat.is_lt(picked,first) == True{} : Bool},
  once: Laws.Located(Assembly.bits(Row.width(masks),word),before,Nat.add(Row.forced_count(masks),picked))) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),Con{Assembly.group(limit,masks,first),before},Nat.add(Row.forced_count(masks),picked)):
  marked_skip(Assembly.bits(Row.width(masks),word),Assembly.group(limit,masks,first),before,Nat.add(Row.forced_count(masks),picked),
    no_copy(limit,masks,word,first,picked,selected,forward_miss(picked,first,above)),once)

def after_hit(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),spare: Nat,+first: Nat,+before: +List<Assembly.Group>,
  +picked: Nat,+selected: {Laws.choice(limit,masks,word) == Some{picked} : Maybe<&2,Nat>},
  +above: {Nat.is_lt(picked,first) == True{} : Bool},
  once: Laws.Located(Assembly.bits(Row.width(masks),word),before,Nat.add(Row.forced_count(masks),picked))) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before),Nat.add(Row.forced_count(masks),picked)):
  match spare:
    case 0n: prepend_missed(limit,masks,word,first,before,picked,selected,above,once)
    case 1n++k:
      after_hit(limit,masks,word,k,1n+first,Con{Assembly.group(limit,masks,first),before},picked,selected,lt_step(picked,first,above),
        prepend_missed(limit,masks,word,first,before,picked,selected,above,once))

def same_population(+word: +List<Bool>,+groups: +List<Assembly.Group>,+forced: Nat,+a: Nat,+b: Nat,
  same: {a == b : Nat},prior: Laws.Located(word,groups,Nat.add(forced,b))) ->
  Laws.Located(word,groups,Nat.add(forced,a)):
  +reverse = Equal.cong(Nat,Nat,n => Nat.add(forced,n),b,a,Equal.sym(Nat,a,b,same))
  %reverse : Laws.Located(word,groups,_)
  prior

def enter_hit(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),spare: Nat,+first: Nat,+before: +List<Assembly.Group>,
  +selected: {Laws.choice(limit,masks,word) == Some{first} : Maybe<&2,Nat>},
  prior: Members.NoRow(Assembly.bits(Row.width(masks),word),before)) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before),
    Nat.add(Row.forced_count(masks),first)):
  match spare:
    case 0n: (0n,({==},(one_copy(limit,masks,word,first,selected),prior)))
    case 1n+k:
      after_hit(limit,masks,word,k,1n+first,Con{Assembly.group(limit,masks,first),before},first,selected,lt_next(first),
        (0n,({==},(one_copy(limit,masks,word,first,selected),prior))))

def at_hit(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+spare: Nat,+first: Nat,+before: +List<Assembly.Group>,
  selected: {Laws.choice(limit,masks,word) == Some{Nat.add(first,0n)} : Maybe<&2,Nat>},
  prior: Members.NoRow(Assembly.bits(Row.width(masks),word),before)) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before),
    Nat.add(Row.forced_count(masks),Nat.add(first,0n))):
  +start = Nat.add(first,0n)
  +aligned = A.add_zero(first)
  +yes = Equal.trans(Maybe<&2,Nat>,Laws.choice(limit,masks,word),Some{start},Some{first},selected,
    Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},start,first,aligned))
  same_population(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before),
    Row.forced_count(masks),start,first,aligned,enter_hit(limit,masks,word,spare,first,before,yes,prior))

def less_than_sum(+first: Nat,+gap: Nat,+target: Nat,aligned: {target == 1n+Nat.add(first,gap) : Nat}) ->
  {Nat.is_lt(first,target) == True{} : Bool}:
  +limit : Nat = 1n+Nat.add(first,gap)
  Equal.trans(Bool,Nat.is_lt(first,target),Nat.is_lt(first,limit),True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(first,n),target,limit,aligned),lt_sum(first,gap))

def move_goal(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),+spare: Nat,+first: Nat,+gap: Nat,
  +before: +List<Assembly.Group>,+target: Nat,aligned: {target == Nat.add(1n+first,gap) : Nat},
  prior: Laws.Located(Assembly.bits(Row.width(masks),word),
    Assembly.row_groups(limit,masks,spare,1n+first,Con{Assembly.group(limit,masks,first),before}),Nat.add(Row.forced_count(masks),Nat.add(1n+first,gap)))) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),
    Assembly.row_groups(limit,masks,spare,1n+first,Con{Assembly.group(limit,masks,first),before}),Nat.add(Row.forced_count(masks),target)):
  same_population(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,1n+first,Con{Assembly.group(limit,masks,first),before}),
    Row.forced_count(masks),target,Nat.add(1n+first,gap),aligned,prior)

def seek(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),spare: Nat,+first: Nat,gap: Nat,
  +before: +List<Assembly.Group>,
  +selected: {Laws.choice(limit,masks,word) == Some{Nat.add(first,gap)} : Maybe<&2,Nat>},
  fits: {Nat.is_le(gap,spare) == True{} : Bool},
  prior: Members.NoRow(Assembly.bits(Row.width(masks),word),before)) ->
  Laws.Located(Assembly.bits(Row.width(masks),word),Assembly.row_groups(limit,masks,spare,first,before),
    Nat.add(Row.forced_count(masks),Nat.add(first,gap))):
  match spare gap:
    case n 0n: at_hit(limit,masks,word,n,first,before,selected,prior)
    case 0n 1n+k: Empty.absurd(
      Laws.Located(Assembly.bits(Row.width(masks),word),Con{Assembly.group(limit,masks,first),before},
        Nat.add(Row.forced_count(masks),Nat.add(first,1n+k))),A.false_true(fits))
    case 1n++n 1n++k:
      +target = Nat.add(first,1n+k)
      +next = Nat.add(1n+first,k)
      +change = A.add_succ(first,k)
      +same = Equal.trans(Maybe<&2,Nat>,Laws.choice(limit,masks,word),Some{target},Some{next},selected,
        Equal.cong(Nat,Maybe<&2,Nat>,n => Some{n},target,next,change))
      +less = less_than_sum(first,k,target,change)
      move_goal(limit,masks,word,n,first,k,before,target,change,
        seek(limit,masks,word,n,1n+first,k,Con{Assembly.group(limit,masks,first),before},same,fits,
          (no_copy(limit,masks,word,first,target,selected,reverse_miss(first,target,less)),prior)))

def classify(+limit: Nat,+masks: +List<Row.Cell>,+word: Word(Row.width(masks)),selected: Maybe<&2,Nat>,
  same: {Laws.choice(limit,masks,word) == selected : Maybe<&2,Nat>},
  fit: Members.FitsPick(selected,Row.free_count(masks))) ->
  Laws.Classification(Assembly.bits(Row.width(masks),word),Assembly.options(limit,masks),Row.forced_count(masks),selected):
  match selected:
    case None{}: never(limit,masks,word,Row.free_count(masks),0n,[],same,Unit{})
    case Some{picked}: seek(limit,masks,word,Row.free_count(masks),0n,picked,[],same,fit,Unit{})

def Laws.codec_roof_assembly_choice_complete(limit,masks,word):
  +forced = Row.forced_count(masks)
  +selected = Members.pick_from(masks,word)
  classify(limit,masks,word,Laws.choice(limit,masks,word),{==},
    permitted_bound(limit,forced,selected,Row.free_count(masks),Members.codec_roof_assembly_population_in_range(masks,word)))

def extend_located(+word: +List<Bool>,+groups: +List<Assembly.Group>,+prior: Assembly.Layout,+slots: Nat,+wanted: Nat,+before: Assembly.Bins,
  +source: Nat,+population: Nat,+within: {Nat.is_le(1n+wanted,slots) == True{} : Bool},
  prior_once: Members.OneSource(prior,slots,0n,before,source),
  row_once: Laws.Located(word,groups,population)) ->
  {Members.multiplicity(Assembly.RowLayout{word,prior},Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)) ==
    Board.size(Nat.is_eq(Nat.add(source,population),wanted)) : Nat}:
  (offset,located) = row_once
  Members.codec_roof_assembly_unique_bucket(word,prior,wanted,slots,before,groups,source,offset,population,within,prior_once,located)

def extend_classified(+word: +List<Bool>,+groups: +List<Assembly.Group>,+prior: Assembly.Layout,+slots: Nat,+wanted: Nat,+before: Assembly.Bins,
  +source: Nat,+forced: Nat,selected: Maybe<&2,Nat>,within: {Nat.is_le(1n+wanted,slots) == True{} : Bool},
  prior_once: Members.OneSource(prior,slots,0n,before,source),checked: Laws.Classification(word,groups,forced,selected)) ->
  {Members.multiplicity(Assembly.RowLayout{word,prior},Assembly.bucket(Assembly.Bins{Assembly.tabulate(slots,slots,0n,before,groups)},wanted)) ==
    Laws.extension(source,forced,selected,wanted) : Nat}:
  match selected:
    case None{}: Members.codec_roof_assembly_missing_bucket(word,prior,wanted,slots,before,groups,within,Inr{checked})
    case Some{picked}: extend_located(word,groups,prior,slots,wanted,before,source,Nat.add(forced,picked),within,prior_once,checked)

def Laws.codec_roof_assembly_classified_bucket(limit,masks,word,prior,wanted,slots,before,source,within,once):
  extend_classified(Assembly.bits(Row.width(masks),word),Assembly.options(limit,masks),prior,slots,wanted,before,source,
    Row.forced_count(masks),Laws.choice(limit,masks,word),within,once,Laws.codec_roof_assembly_choice_complete(limit,masks,word))

def positive_seed_slots(+layout: Assembly.Layout,left: Nat,+index: Nat) ->
  Members.NoSource(layout,left,1n+index,Assembly.Seed{}):
  match left:
    case 0n: Unit{}
    case 1n+k: ({==},positive_seed_slots(layout,k,1n+index))

def Laws.codec_roof_assembly_seed_occurrences(layout,tail):
  match layout:
    case Assembly.Ground{}: ({==},positive_seed_slots(Assembly.Ground{},tail,0n))
    case Assembly.RowLayout{+word,+prior}: ({==},positive_seed_slots(Assembly.RowLayout{word,prior},tail,0n))

def Laws.codec_roof_assembly_first_bucket(limit,masks,word,wanted,tail,within):
  Laws.codec_roof_assembly_classified_bucket(limit,masks,word,Assembly.Ground{},wanted,1n+tail,Assembly.Seed{},0n,within,
    Laws.codec_roof_assembly_seed_occurrences(Assembly.Ground{},tail))
