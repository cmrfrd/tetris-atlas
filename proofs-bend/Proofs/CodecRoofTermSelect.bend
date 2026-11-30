import Base
import ./CodecRoofSpanWrite.bend as Read
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofMerge.bend as Merge
import ./Arithmetic.bend as A
import ./CodecArrayUpdate.bend as U
import ./CodecArrayUpdateLaws.bend as Update
import ./CodecRoofEmitLaws.bend as Emit
import ./CodecRoofSpanInsert.bend as Insert
import ./CodecRoofTerms.bend as TermProof
import ./CodecRoofTermsLaws.bend as Terms
import ./CodecRoofTermSelectLaws.bend as Laws

def skip_label(+wanted: Nat,+odd: Bool,+holes: Nat,+parity: Bool,value: Digits.Number,+more: +List<Band.Upper>,
  skipped: {Laws.matches(wanted,odd,holes,Terms.parity(parity)) == False{} : Bool}) ->
  {Laws.lookup(wanted,odd,Terms.add_label(holes,parity,value,more)) == Laws.lookup(wanted,odd,more) : Digits.Number}:
  match value:
    case Digits.NumberZero{}: {==}
    case Digits.NumberDigit{_,_}:
      Equal.cong(Bool,Digits.Number,keep => Bool.pick(Digits.Number,keep,value,Laws.lookup(wanted,odd,more)),
        Laws.matches(wanted,odd,holes,Terms.parity(parity)),False{},skipped)

def take_label(+wanted: Nat,+odd: Bool,+holes: Nat,+parity: Bool,value: Digits.Number,+more: +List<Band.Upper>,
  selected: {Laws.matches(wanted,odd,holes,Terms.parity(parity)) == True{} : Bool},
  empty: {Laws.lookup(wanted,odd,more) == Digits.NumberZero{} : Digits.Number}) ->
  {Laws.lookup(wanted,odd,Terms.add_label(holes,parity,value,more)) == value : Digits.Number}:
  match value:
    case Digits.NumberZero{}: empty
    case Digits.NumberDigit{_,_}:
      Equal.cong(Bool,Digits.Number,keep => Bool.pick(Digits.Number,keep,value,Laws.lookup(wanted,odd,more)),
        Laws.matches(wanted,odd,holes,Terms.parity(parity)),True{},selected)

def eq_refl(value: Nat) -> {Nat.is_eq(value,value) == True{} : Bool}:
  match value:
    case 0n: {==}
    case 1n+k: eq_refl(k)

def lt_ne(+a: Nat,+b: Nat,less: {Nat.is_lt(a,b) == True{} : Bool}) ->
  {Nat.is_eq(a,b) == False{} : Bool} & {Nat.is_eq(b,a) == False{} : Bool}:
  match a b:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool} & {True{} == False{} : Bool},A.false_true(less))
    case 0n 1n+k: ({==},{==})
    case 1n+k 0n: Empty.absurd({False{} == False{} : Bool} & {False{} == False{} : Bool},A.false_true(less))
    case 1n++k 1n++j: lt_ne(k,j,less)

def either_misses(+wanted: Nat,+odd: Bool,+holes: Nat,+parity: Bool,apart: {Nat.is_eq(wanted,holes) == False{} : Bool}) ->
  {Laws.matches(wanted,odd,holes,Terms.parity(parity)) == False{} : Bool}:
  Equal.cong(Bool,Bool,hit => Bool.and(hit,Nat.is_eq(Terms.parity(odd),Terms.parity(parity))),Nat.is_eq(wanted,holes),False{},apart)

def skip_pair(+tree: U.Tree<Digits.Number>,+wanted: Nat,+odd: Bool,+holes: Nat,+more: +List<Band.Upper>,
  +apart: {Nat.is_eq(wanted,holes) == False{} : Bool}) ->
  {Laws.lookup(wanted,odd,Terms.add_bucket_pair(tree,holes,more)) == Laws.lookup(wanted,odd,more) : Digits.Number}:
  +even = Terms.at(tree,Emit.slot(holes,False{}))
  +odd_digit = Terms.at(tree,Emit.slot(holes,True{}))
  +half = Terms.add_label(holes,False{},even,more)
  Equal.trans(Digits.Number,Laws.lookup(wanted,odd,Terms.add_bucket_pair(tree,holes,more)),
    Laws.lookup(wanted,odd,half),Laws.lookup(wanted,odd,more),
    skip_label(wanted,odd,holes,True{},odd_digit,half,either_misses(wanted,odd,holes,True{},apart)),
    skip_label(wanted,odd,holes,False{},even,more,either_misses(wanted,odd,holes,False{},apart)))

def parity_match(+wanted: Nat,+odd: Bool,+holes: Nat,+parity: Bool,same: {holes == wanted : Nat}) ->
  {Laws.matches(wanted,odd,holes,Terms.parity(parity)) == Nat.is_eq(Terms.parity(odd),Terms.parity(parity)) : Bool}:
  +bit = Nat.is_eq(Terms.parity(odd),Terms.parity(parity))
  Equal.trans(Bool,Laws.matches(wanted,odd,holes,Terms.parity(parity)),Bool.and(Nat.is_eq(wanted,wanted),bit),bit,
    Equal.cong(Nat,Bool,h => Laws.matches(wanted,odd,h,Terms.parity(parity)),holes,wanted,same),
    Equal.cong(Bool,Bool,b => Bool.and(b,bit),Nat.is_eq(wanted,wanted),True{},eq_refl(wanted)))

def take_pair(+tree: U.Tree<Digits.Number>,+wanted: Nat,odd: Bool,+holes: Nat,+more: +List<Band.Upper>,
  +same: {holes == wanted : Nat},
  empty: {Laws.lookup(wanted,odd,more) == Digits.NumberZero{} : Digits.Number}) ->
  {Laws.lookup(wanted,odd,Terms.add_bucket_pair(tree,holes,more)) ==
    Terms.at(tree,Emit.slot(wanted,odd)) : Digits.Number}:
  match odd:
    case False{}:
      +even = Terms.at(tree,Emit.slot(holes,False{}))
      +uneven = Terms.at(tree,Emit.slot(holes,True{}))
      +after_even = Terms.add_label(holes,False{},even,more)
      Equal.trans(Digits.Number,Laws.lookup(wanted,False{},Terms.add_bucket_pair(tree,holes,more)),
        Laws.lookup(wanted,False{},after_even),Terms.at(tree,Emit.slot(wanted,False{})),
        skip_label(wanted,False{},holes,True{},uneven,after_even,parity_match(wanted,False{},holes,True{},same)),
        Equal.trans(Digits.Number,Laws.lookup(wanted,False{},after_even),even,Terms.at(tree,Emit.slot(wanted,False{})),
          take_label(wanted,False{},holes,False{},even,more,parity_match(wanted,False{},holes,False{},same),empty),
          Equal.cong(Nat,Digits.Number,h => Terms.at(tree,Emit.slot(h,False{})),holes,wanted,same)))
    case True{}:
      +even = Terms.at(tree,Emit.slot(holes,False{}))
      +uneven = Terms.at(tree,Emit.slot(holes,True{}))
      +after_even = Terms.add_label(holes,False{},even,more)
      Equal.trans(Digits.Number,Laws.lookup(wanted,True{},Terms.add_bucket_pair(tree,holes,more)),uneven,Terms.at(tree,Emit.slot(wanted,True{})),
        take_label(wanted,True{},holes,True{},uneven,after_even,parity_match(wanted,True{},holes,True{},same),
          Equal.trans(Digits.Number,Laws.lookup(wanted,True{},after_even),Laws.lookup(wanted,True{},more),Digits.NumberZero{},
            skip_label(wanted,True{},holes,False{},even,more,parity_match(wanted,True{},holes,False{},same)),empty)),
        Equal.cong(Nat,Digits.Number,h => Terms.at(tree,Emit.slot(h,True{})),holes,wanted,same))

def skip_after(count: Nat,+tree: U.Tree<Digits.Number>,+holes: Nat,+wanted: Nat,+odd: Bool,+more: +List<Band.Upper>,
  +beyond: {Nat.is_lt(wanted,holes) == True{} : Bool}) ->
  {Laws.lookup(wanted,odd,Terms.paired_terms(count,tree,holes,more)) == Laws.lookup(wanted,odd,more) : Digits.Number}:
  match count:
    case 0n: {==}
    case 1n++k:
      apart = Pair.fst({Nat.is_eq(wanted,holes) == False{} : Bool},{Nat.is_eq(holes,wanted) == False{} : Bool},lt_ne(wanted,holes,beyond))
      +inserted = Terms.add_bucket_pair(tree,holes,more)
      Equal.trans(Digits.Number,Laws.lookup(wanted,odd,Terms.paired_terms(k,tree,1n+holes,inserted)),Laws.lookup(wanted,odd,inserted),Laws.lookup(wanted,odd,more),
        skip_after(k,tree,1n+holes,wanted,odd,inserted,A.le_lt(wanted,holes,A.le_step(1n+wanted,holes,A.lt_succ_le(wanted,holes,beyond)))),
        skip_pair(tree,wanted,odd,holes,more,apart))

def find_between(before: Nat,+after: Nat,+tree: U.Tree<Digits.Number>,+holes: Nat,+wanted: Nat,+odd: Bool,+more: +List<Band.Upper>,
  +at: {Nat.add(before,holes) == wanted : Nat},
  empty: {Laws.lookup(wanted,odd,more) == Digits.NumberZero{} : Digits.Number}) ->
  {Laws.lookup(wanted,odd,Terms.paired_terms(1n+Nat.add(before,after),tree,holes,more)) ==
    Terms.at(tree,Emit.slot(wanted,odd)) : Digits.Number}:
  match before:
    case 0n:
      +inserted = Terms.add_bucket_pair(tree,holes,more)
      +strict = Equal.trans(Bool,Nat.is_lt(wanted,1n+holes),Nat.is_lt(holes,1n+holes),True{},
        Equal.cong(Nat,Bool,h => Nat.is_lt(h,1n+holes),wanted,holes,Equal.sym(Nat,holes,wanted,at)),
        A.le_lt(holes,holes,A.le_refl(holes)))
      Equal.trans(Digits.Number,Laws.lookup(wanted,odd,Terms.paired_terms(after,tree,1n+holes,inserted)),
        Laws.lookup(wanted,odd,inserted),Terms.at(tree,Emit.slot(wanted,odd)),
        skip_after(after,tree,1n+holes,wanted,odd,inserted,strict),
        take_pair(tree,wanted,odd,holes,more,at,empty))
    case 1n++k:
      +inserted = Terms.add_bucket_pair(tree,holes,more)
      +later = Nat.add(k,holes)
      +strict = Equal.trans(Bool,Nat.is_lt(holes,wanted),Nat.is_lt(holes,1n+later),True{},
        Equal.cong(Nat,Bool,h => Nat.is_lt(holes,h),wanted,1n+later,Equal.sym(Nat,1n+later,wanted,at)),
        A.le_lt(holes,later,Insert.min_le_sum(k,holes)))
      apart = Pair.snd({Nat.is_eq(holes,wanted) == False{} : Bool},{Nat.is_eq(wanted,holes) == False{} : Bool},lt_ne(holes,wanted,strict))
      find_between(k,after,tree,1n+holes,wanted,odd,inserted,
        Equal.trans(Nat,Nat.add(k,1n+holes),1n+later,wanted,A.add_succ(k,holes),at),
        Equal.trans(Digits.Number,Laws.lookup(wanted,odd,inserted),Laws.lookup(wanted,odd,more),Digits.NumberZero{},
          skip_pair(tree,wanted,odd,holes,more,apart),empty))

def find_label(+tree: U.Tree<Digits.Number>,+cap: Nat,+holes: Nat,+odd: Bool,
  within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool}) ->
  {Laws.lookup(holes,odd,Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[])) == Terms.at(tree,Emit.slot(holes,odd)) : Digits.Number}:
  +top = Terms.max_holes(cap)
  +after = Nat.sub(top,holes)
  +split = Nat.add(holes,after)
  Equal.trans(Digits.Number,Laws.lookup(holes,odd,Terms.paired_terms(1n+top,tree,0n,[])),
    Laws.lookup(holes,odd,Terms.paired_terms(1n+split,tree,0n,[])),Terms.at(tree,Emit.slot(holes,odd)),
    Equal.cong(Nat,Digits.Number,n => Laws.lookup(holes,odd,Terms.paired_terms(1n+n,tree,0n,[])),
      top,split,Equal.sym(Nat,split,top,A.sub_partition(top,holes,within))),
    find_between(holes,after,tree,0n,holes,odd,[],A.add_zero(holes),{==}))

def get_digit(+tree: U.Tree<Digits.Number>,+index: Nat,
  read: U.ReadAt(Digits.Number,U.build(Digits.Number,tree),Update.extent(Digits.Number,U.build(Digits.Number,tree)),U32.from_nat(index))) ->
  {Terms.at(tree,index) == Read.value(Digits.Number,Array.get(Digits.Number,U.build(Digits.Number,tree),U32.from_nat(index))) : Digits.Number}:
  (+digit,(actual,model)) = read
  +at = U32.from_nat(index)
  Equal.trans(Digits.Number,Terms.at(tree,index),digit,
    Read.value(Digits.Number,Array.get(Digits.Number,U.build(Digits.Number,tree),at)),model,
    Equal.cong(Array<Digits.Number> & Digits.Number,Digits.Number,Read.value(Digits.Number),
      (U.build(Digits.Number,tree),digit),Array.get(Digits.Number,U.build(Digits.Number,tree),at),
      Equal.sym(Array<Digits.Number> & Digits.Number,Array.get(Digits.Number,U.build(Digits.Number,tree),at),
        (U.build(Digits.Number,tree),digit),actual)))

def with_view(-table: Array<Digits.Number>,+cap: Nat,+remaining: Nat,+peak: Merge.Sizes,+holes: Nat,+odd: Bool,
  within: {Nat.is_le(holes,Terms.max_holes(cap)) == True{} : Bool},view: Terms.FinishView(table,cap,remaining,peak)) ->
  {Laws.observed(holes,odd,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)) ==
    Some{Read.value(Digits.Number,Array.get(Digits.Number,table,U32.from_nat(Emit.slot(holes,odd))))} : Maybe<&2,Digits.Number>}:
  (+tree,(same,finished)) = view
  +query = Emit.slot(holes,odd)
  +at = U32.from_nat(query)
  +width = Update.extent(Digits.Number,U.build(Digits.Number,tree))
  +terms = Terms.paired_terms(1n+Terms.max_holes(cap),tree,0n,[])
  +choice = Laws.lookup(holes,odd,terms)
  -selected = Read.value(Digits.Number,Array.get(Digits.Number,table,at))
  +from_tree = Read.value(Digits.Number,Array.get(Digits.Number,U.build(Digits.Number,tree),at))
  Equal.trans(Maybe<&2,Digits.Number>,Laws.observed(holes,odd,Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak)),
    Some{choice},Some{selected},
    Equal.cong(Merge.Spectrum,Maybe<&2,Digits.Number>,Laws.observed(holes,odd),
      Merge.finish(Merge.Running{remaining,Merge.Last{table}},cap,peak),Merge.Closed{terms,remaining,peak},finished),
    Equal.cong(Digits.Number,Maybe<&2,Digits.Number>,digit => Some{digit},choice,selected,
      Equal.trans(Digits.Number,choice,Terms.at(tree,query),selected,
        find_label(tree,cap,holes,odd,within),
        Equal.trans(Digits.Number,Terms.at(tree,query),from_tree,selected,
          get_digit(tree,query,U.native_read_at_known_size(Digits.Number,U.build(Digits.Number,tree),width,at,U.size_matches(Digits.Number,U.build(Digits.Number,tree)))),
          Equal.cong(Array<Digits.Number>,Digits.Number,array => Read.value(Digits.Number,Array.get(Digits.Number,array,at)),
            U.build(Digits.Number,tree),table,same)))))

def Laws.codec_roof_finished_bin_exact(table,cap,remaining,peak,holes,odd,within):
  with_view(table,cap,remaining,peak,holes,odd,within,Terms.codec_roof_finish_pairs_exact(table,cap,remaining,peak))
