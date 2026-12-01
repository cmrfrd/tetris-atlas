import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecRoofLayout.bend as Layout
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofTerminalRowsLaws.bend as Terminal
import ./CodecRoofTraceAvailableLaws.bend as Laws
import ./CodecRoofTraceChoice.bend as ChoiceProof
import ./CodecRoofTraceChoiceLaws.bend as Choice
import ./CodecRoofUpperMembershipLaws.bend as Members
import ./CodecRoofUpperOptions.bend as OptionsProof
import ./CodecRoofUpperOptionsLaws.bend as Options
import ./CodecRoofUpperWordsLaws.bend as Words
import ./Equality.bend as Eq

def exact_one(+range: Bool,+mask: Bool,inside: {range == True{} : Bool},allowed: {mask == True{} : Bool}) ->
  {Bool.pick(Nat,Bool.and(range,mask),1n,0n) == 1n : Nat}:
  match range mask:
    case True{} True{}: {==}
    case True{} False{}: Empty.absurd({0n == 1n : Nat},A.false_true(allowed))
    case False{} _: Empty.absurd({0n == 1n : Nat},A.false_true(inside))

def native_copy(+left: Nat,+offset: Nat,+want: U32,+yes: U32,+no: U32,
  +bound: {Nat.is_le(left,240n) == True{} : Bool},+inside: {Nat.is_lt(offset,left) == True{} : Bool},
  +value: {16n+offset == U32.to_nat(want) : Nat},mask: {Upper.matches(want,yes,no) == True{} : Bool}) ->
  {Options.copies(U32.to_nat(want),Upper.options(left,yes,no)) == 1n : Nat}:
  +code : Nat = 16n+offset
  +bits = U32.from_nat(code)
  +fits = A.le_trans(1n+offset,left,240n,A.lt_succ_le(offset,left,inside),bound)
  +bits_equal = Layout.native_value_injective(bits,want,
    Equal.trans(Nat,U32.to_nat(bits),code,U32.to_nat(want),OptionsProof.pack_exact(offset,fits),value))
  +native = Upper.options(left,yes,no)
  +known = Options.codec_roof_upper_option_copies(left,offset,yes,no,bound)
  +match_bits = Equal.cong(U32,Bool,b => Upper.matches(b,yes,no),bits,want,bits_equal)
  +allowed = Equal.trans(Bool,Upper.matches(bits,yes,no),Upper.matches(want,yes,no),True{},match_bits,mask)
  Equal.trans(Nat,Options.copies(U32.to_nat(want),native),Options.copies(code,native),1n,
    Equal.cong(Nat,Nat,b => Options.copies(b,native),U32.to_nat(want),code,Equal.sym(Nat,code,U32.to_nat(want),value)),
    Equal.trans(Nat,Options.copies(code,native),Options.selected(left,offset,yes,no),1n,known,
      exact_one(Nat.is_lt(offset,left),Upper.matches(bits,yes,no),inside,allowed)))

def selected_native(+bits: U32,+yes: U32,+no: U32,+range: {Laws.byte_range(bits) == True{} : Bool},
  mask: {Upper.matches(bits,yes,no) == True{} : Bool}) ->
  {Options.copies(U32.to_nat(bits),Upper.options(240n,yes,no)) == 1n : Nat}:
  +code = U32.to_nat(bits)
  +lower = Nat.is_le(16n,code)
  +upper = Nat.is_lt(code,256n)
  +offset = Nat.sub(code,16n)
  +value = A.sub_partition(code,16n,Eq.and_left(lower,upper,range))
  +inside = Equal.trans(Bool,Nat.is_lt(offset,240n),upper,True{},
    Equal.cong(Nat,Bool,n => Nat.is_lt(n,256n),16n+offset,code,value),
    Eq.and_right(lower,upper,range))
  native_copy(240n,offset,bits,yes,no,{==},inside,value,mask)

def prepend_chosen(+byte: Upper.Byte,+wanted: U32,+layout: Words.Layout(),
  +selected: Maybe<&2,+List<Upper.Byte>>,found: {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  picked: Laws.Chosen(layout,selected)) -> Laws.Chosen(Con{wanted,layout},Choice.prepend(byte,selected)):
  (+word,(same,codes)) = picked
  +right : Maybe<&2,+List<Upper.Byte>> = Some{word}
  (Con{byte,word},(Equal.cong(Maybe<&2,+List<Upper.Byte>>,Maybe<&2,+List<Upper.Byte>>,Choice.prepend(byte),selected,right,same),
    ChoiceProof.prepend_codes(byte,word,wanted,layout,found,codes)))

def choose_step(hit: Bool,+byte: Upper.Byte,+wanted: U32,+layout: Words.Layout(),+more: +List<Upper.Byte>,
  first: Unit -> Maybe<&2,+List<Upper.Byte>>,last: Unit -> Maybe<&2,+List<Upper.Byte>>,
  found: {hit == True{} : Bool} -> {Nat.is_eq(U32.to_nat(wanted),Members.code(byte)) == True{} : Bool},
  count: {Nat.add(Bool.pick(Nat,hit,1n,0n),Options.copies(U32.to_nat(wanted),more)) == 1n : Nat},
  current: Unit -> Laws.Chosen(layout,first(Unit{})),
  later: {Options.copies(U32.to_nat(wanted),more) == 1n : Nat} -> Laws.Chosen(Con{wanted,layout},last(Unit{}))) ->
  Laws.Chosen(Con{wanted,layout},Choice.choose(hit,_ => Choice.prepend(byte,first(Unit{})),last)):
  match hit:
    case True{}: prepend_chosen(byte,wanted,layout,first(Unit{}),found({==}),current(Unit{}))
    case False{}: later(count)

def next_choice(+all: +List<Upper.Byte>,+shapes: +List<Game.Shape>,+tail: +List<Upper.Stage>,+wanted: U32,+layout: Words.Layout(),
  +choices: +List<Upper.Byte>,count: {Options.copies(U32.to_nat(wanted),choices) == 1n : Nat},
  +valid_tail: Laws.Chosen(layout,Choice.selected(tail,Upper.head_options(tail),layout))) ->
  Laws.Chosen(Con{wanted,layout},Choice.selected(Con{Upper.Stage{all,shapes},tail},choices,Con{wanted,layout})):
  match choices:
    case Nil{}:
      Empty.absurd(Laws.Chosen(Con{wanted,layout},None{}),
        A.false_true(Equal.cong(Nat,Bool,n => Nat.is_lt(0n,n),0n,1n,count)))
    case Con{Upper.Byte{+bits,+holes,+cells},+more}:
      +byte : Upper.Byte = Upper.Byte{bits,holes,cells}
      +stages : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      choose_step(Nat.is_eq(U32.to_nat(wanted),U32.to_nat(bits)),byte,wanted,layout,more,
        _ => Choice.selected(tail,Upper.head_options(tail),layout),
        _ => Choice.selected(stages,more,Con{wanted,layout}),
        seen => seen,count,_ => valid_tail,
        copies => next_choice(all,shapes,tail,wanted,layout,more,copies,valid_tail))

def wrong_width(+n: Nat,proof: {0n == 1n+n : Nat}) -> Empty:
  A.false_true(Equal.cong(Nat,Bool,k => Nat.is_lt(0n,k),0n,1n+n,proof))

def scheduled(+fixed: +List<Count.Fixed>,+layers: +List<+List<Game.Shape>>,+layout: Words.Layout(),
  length: {List.length(&2,Count.Fixed,fixed) == List.length(&2,+List<Game.Shape>,layers) : Nat},
  +range: {Laws.tall_bytes(layout) == True{} : Bool},+fits: {Upper.fits_masks(12n,fixed,layout) == True{} : Bool}) ->
  Laws.Chosen(layout,Choice.selected(Upper.stages(Upper.columns(fixed),layers),
    Upper.head_options(Upper.stages(Upper.columns(fixed),layers)),layout)):
  match fixed layers layout:
    case Nil{} _ Nil{}: ([],({==},{==}))
    case Nil{} _ Con{wanted,rest}: Empty.absurd(Laws.Chosen(Con{wanted,rest},None{}),A.false_true(fits))
    case Con{Count.Fixed{ones,zeros},more} _ Nil{}: Empty.absurd(Laws.Chosen([],Choice.selected(Upper.stages(Upper.columns(Con{Count.Fixed{ones,zeros},more}),layers),
      Upper.head_options(Upper.stages(Upper.columns(Con{Count.Fixed{ones,zeros},more}),layers)),[])),A.false_true(fits))
    case Con{Count.Fixed{_,_},more} Nil{} Con{wanted,rest}:
      +n = List.length(&2,Count.Fixed,more)
      Empty.absurd(Laws.Chosen(Con{wanted,rest},None{}),wrong_width(n,Equal.sym(Nat,1n+n,0n,length)))
    case Con{Count.Fixed{+ones,+zeros},+more} Con{+shapes,+later} Con{+wanted,+rest}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      +local = Upper.options(240n,yes,no)
      +tail = Upper.stages(Upper.columns(more),later)
      +at = Laws.byte_range(wanted)
      +remaining = Laws.tall_bytes(rest)
      +mask = Upper.matches(wanted,yes,no)
      +following = Upper.fits_masks(12n,more,rest)
      +left = List.length(&2,Count.Fixed,more)
      +right = List.length(&2,+List<Game.Shape>,later)
      next_choice(local,shapes,tail,wanted,rest,local,
        selected_native(wanted,yes,no,Eq.and_left(at,remaining,range),Eq.and_left(mask,following,fits)),
        scheduled(more,later,rest,Equal.cong(Nat,Nat,A.predecessor,1n+left,1n+right,length),
          Eq.and_right(at,remaining,range),Eq.and_right(mask,following,fits)))

def layers_count(plan: Frontier.Plan) -> Nat:
  Frontier.Plan{layers,_} = plan
  List.length(&2,+List<Game.Shape>,layers)

def using_plan(+prefix: +List<Bool>,+plan: Frontier.Plan,+layout: Words.Layout(),
  width: {10n == layers_count(plan) : Nat},range: {Laws.tall_bytes(layout) == True{} : Bool},
  fits: {Upper.fits_masks(12n,Upper.masks(10n,prefix),layout) == True{} : Bool}) ->
  Laws.Chosen(layout,Choice.selected(Words.prefix_schedule(prefix,plan),Upper.head_options(Words.prefix_schedule(prefix,plan)),layout)):
  match plan:
    case Frontier.Plan{+layers,_}:
      +fixed = Upper.masks(10n,prefix)
      scheduled(fixed,layers,layout,Equal.trans(Nat,List.length(&2,Count.Fixed,fixed),10n,List.length(&2,+List<Game.Shape>,layers),
        Width.masks_length(10n,prefix),width),range,fits)

def Laws.codec_roof_prefix_upper_word_available(prefix,layout,range,fits):
  using_plan(prefix,Frontier.compile(),layout,{==},range,fits)
