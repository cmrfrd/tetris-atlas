import Base
import ../Tetris/BoardCodec.bend as Codec
import ./Arithmetic.bend as A
import ./CodecRoofWordPrefix.bend as PrefixProof
import ./CodecRoofWordPrefixLaws.bend as Prefix
import ./CodecWordPopulation.bend as PopulationProof
import ./CodecWordPopulationLaws.bend as Words
import ./CodecRoofWordIntervalLaws.bend as Laws

def pop(+left: Nat,expected: Bool,value: Maybe<&2,Word(1n+left)>) -> Maybe<&2,Word(left)>:
  match expected value:
    case _ None{}: None{}
    case False{} Some{WCon{False{},tail}}: Some{tail}
    case True{} Some{WCon{True{},tail}}: Some{tail}
    case _ _: None{}

def project(route: Words.Route,+left: Nat,word: Word(Words.full_size(route,left))) -> Maybe<&2,Word(left)>:
  match route:
    case Words.Root{}: Some{word}
    case Words.Branch{bit,parent}: pop(left,bit,project(parent,1n+left,word))

def projected_observes(+left: Nat,value: Maybe<&2,Word(left)>,prefix: +List<Bool>) -> Bool:
  match value:
    case None{}: False{}
    case Some{suffix}: Prefix.observe(left,suffix,prefix)

def pop_observed(+left: Nat,bit: Bool,value: Maybe<&2,Word(1n+left)>,+prefix: +List<Bool>) ->
  {projected_observes(1n+left,value,Con{bit,prefix}) == projected_observes(left,pop(left,bit,value),prefix) : Bool}:
  match bit value:
    case _ None{}: {==}
    case False{} Some{WCon{False{},_}}: {==}
    case False{} Some{WCon{True{},_}}: {==}
    case True{} Some{WCon{False{},_}}: {==}
    case True{} Some{WCon{True{},_}}: {==}

def same_observation(route: Words.Route,+left: Nat,+word: Word(Words.full_size(route,left)),+extra: +List<Bool>) ->
  {Prefix.observe(Words.full_size(route,left),word,Laws.forward(route,extra)) ==
    projected_observes(left,project(route,left,word),extra) : Bool}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +view = project(parent,1n+left,word)
      Equal.trans(Bool,Prefix.observe(Words.full_size(parent,1n+left),word,Laws.forward(parent,Con{bit,extra})),
        projected_observes(1n+left,view,Con{bit,extra}),projected_observes(left,pop(left,bit,view),extra),
        same_observation(parent,1n+left,word,Con{bit,extra}),pop_observed(left,bit,view,extra))

def pops_valid(+left: Nat,bit: Bool,word: Word(left)) ->
  {pop(left,bit,Some{WCon{bit,word}}) == Some{word} : Maybe<&2,Word(left)>}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def round_project(route: Words.Route,+left: Nat,+suffix: Word(left)) ->
  {project(route,left,Words.fill(route,left,suffix)) == Some{suffix} : Maybe<&2,Word(left)>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +next : Word(1n+left) = WCon{bit,suffix}
      +before = project(parent,1n+left,Words.fill(parent,1n+left,next))
      +cut = pop(left,bit,Some{next})
      Equal.trans(Maybe<&2,Word(left)>,pop(left,bit,before),cut,Some{suffix},
        Equal.cong(Maybe<&2,Word(1n+left)>,Maybe<&2,Word(left)>,value => pop(left,bit,value),before,Some{next},
          round_project(parent,1n+left,next)),pops_valid(left,bit,suffix))

def accepts_path(+route: Words.Route,+left: Nat,+suffix: Word(left)) ->
  {Prefix.observe(Words.full_size(route,left),Words.fill(route,left,suffix),Laws.forward(route,[])) == True{} : Bool}:
  +full = Words.fill(route,left,suffix)
  +view = project(route,left,full)
  Equal.trans(Bool,Prefix.observe(Words.full_size(route,left),full,Laws.forward(route,[])),projected_observes(left,view,[]),True{},
    same_observation(route,left,full,[]),
    Equal.trans(Bool,projected_observes(left,view,[]),Prefix.observe(left,suffix,[]),True{},
      Equal.cong(Maybe<&2,Word(left)>,Bool,value => projected_observes(left,value,[]),view,Some{suffix},round_project(route,left,suffix)),
      PrefixProof.no_prefix(left,suffix)))

def cons_if(+left: Nat,value: Maybe<&2,Word(left)>,rest: +List<Word(left)>) -> +List<Word(left)>:
  match value:
    case None{}: rest
    case Some{word}: Con{word,rest}

def step_cons(+left: Nat,bit: Bool,value: Maybe<&2,Word(1n+left)>,+rest: +List<Word(1n+left)>) ->
  {Words.drop_head(left,bit,cons_if(1n+left,value,rest)) ==
    cons_if(left,pop(left,bit,value),Words.drop_head(left,bit,rest)) : +List<Word(left)>}:
  match bit value:
    case _ None{}: {==}
    case False{} Some{WCon{False{},_}}: {==}
    case False{} Some{WCon{True{},_}}: {==}
    case True{} Some{WCon{False{},_}}: {==}
    case True{} Some{WCon{True{},_}}: {==}

def follow_cons(route: Words.Route,+left: Nat,+word: Word(Words.full_size(route,left)),+rest: +List<Word(Words.full_size(route,left))>) ->
  {Words.follow(route,left,Con{word,rest}) ==
    cons_if(left,project(route,left,word),Words.follow(route,left,rest)) : +List<Word(left)>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +view = project(parent,1n+left,word)
      +later = Words.follow(parent,1n+left,rest)
      +whole = Words.follow(parent,1n+left,Con{word,rest})
      +rebuilt = cons_if(1n+left,view,later)
      Equal.trans(+List<Word(left)>,Words.drop_head(left,bit,whole),Words.drop_head(left,bit,rebuilt),
        cons_if(left,pop(left,bit,view),Words.drop_head(left,bit,later)),
        Equal.cong(+List<Word(1n+left)>,+List<Word(left)>,items => Words.drop_head(left,bit,items),whole,rebuilt,
          follow_cons(parent,1n+left,word,rest)),step_cons(left,bit,view,later))

def keeps_one(+left: Nat,view: Maybe<&2,Word(left)>,+tail: +List<Word(left)>,
  valid: {projected_observes(left,view,[]) == True{} : Bool}) ->
  {List.length(&2,Word(left),cons_if(left,view,tail)) == 1n+List.length(&2,Word(left),tail) : Nat}:
  match view:
    case None{}:
      Empty.absurd({List.length(&2,Word(left),tail) == 1n+List.length(&2,Word(left),tail) : Nat},A.false_true(valid))
    case Some{_}: {==}

def empty_step(left: Nat,bit: Bool) -> {Words.drop_head(left,bit,[]) == [] : +List<Word(left)>}:
  match bit:
    case False{}: {==}
    case True{}: {==}

def no_items(route: Words.Route,+left: Nat) -> {Words.follow(route,left,[]) == [] : +List<Word(left)>}:
  match route:
    case Words.Root{}: {==}
    case Words.Branch{+bit,+parent}:
      +xs = Words.follow(parent,1n+left,[])
      Equal.trans(+List<Word(left)>,Words.drop_head(left,bit,xs),Words.drop_head(left,bit,[]),[],
        Equal.cong(+List<Word(1n+left)>,+List<Word(left)>,xs => Words.drop_head(left,bit,xs),
          xs,[],no_items(parent,1n+left)),empty_step(left,bit))

def preserves_length(+route: Words.Route,+left: Nat,items: +List<Word(Words.full_size(route,left))>,
  known: Laws.AllObserved(route,left,items)) ->
  {List.length(&2,Word(left),Words.follow(route,left,items)) == List.length(&2,Word(Words.full_size(route,left)),items) : Nat}:
  match items:
    case Nil{}: Equal.cong(+List<Word(left)>,Nat,items => List.length(&2,Word(left),items),Words.follow(route,left,[]),[],no_items(route,left))
    case Con{+head,+tail}:
      (h,t) = known
      +full = Words.full_size(route,left)
      +projected = project(route,left,head)
      +have = Prefix.observe(full,head,Laws.forward(route,[]))
      +need = projected_observes(left,projected,[])
      +rest = Words.follow(route,left,tail)
      +both = Words.follow(route,left,Con{head,tail})
      +combined = cons_if(left,projected,rest)
      +end : Nat = 1n+List.length(&2,Word(left),rest)
      +fit = Equal.trans(Bool,need,have,True{},Equal.sym(Bool,have,need,same_observation(route,left,head,[])),h)
      Equal.trans(Nat,List.length(&2,Word(left),both),List.length(&2,Word(left),combined),1n+List.length(&2,Word(full),tail),
        Equal.cong(+List<Word(left)>,Nat,items => List.length(&2,Word(left),items),both,combined,follow_cons(route,left,head,tail)),
        Equal.trans(Nat,List.length(&2,Word(left),combined),end,1n+List.length(&2,Word(full),tail),keeps_one(left,projected,rest,fit),
          Equal.cong(Nat,Nat,n => 1n+n,List.length(&2,Word(left),rest),List.length(&2,Word(full),tail),preserves_length(route,left,tail,t))))

def Laws.codec_roof_word_interval_count(D,width,rule,boards,known,left,route,context,at_width,observed):
  +full = Words.full_size(route,left)
  +items = boards(full,context)
  +unrestricted = List.length(&2,Word(full),items)
  +filtered = List.length(&2,Word(left),Words.follow(route,left,items))
  +expected = Codec.count(left,Codec.build(~D,~rule,left,context,Words.seen(route)))
  Equal.trans(Nat,unrestricted,filtered,expected,
    Equal.sym(Nat,filtered,unrestricted,preserves_length(route,left,items,observed)),
    Words.codec_word_population_count(~D,~width,~rule,~boards,~known,left,route,context,at_width))
