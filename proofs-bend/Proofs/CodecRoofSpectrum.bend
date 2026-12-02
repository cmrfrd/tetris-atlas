import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofSpectrum.bend as Spectrum
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as Arithmetic
import ./Bits.bend as Bits
import ./Equality.bend as Eq
import ./CodecRoofSpectrumLaws.bend as Laws

def tails(+a: Bool,+b: Bool,order: Cmp,yes: {Cmp.is_eq(Word.cmp.fin(a,b,order)) == True{} : Bool}) ->
  {Cmp.is_eq(order) == True{} : Bool}:
  match order:
    case EQ{}: {==}
    case LT{}: yes
    case GT{}: yes

def heads(a: Bool,b: Bool,order: Cmp,yes: {Cmp.is_eq(Word.cmp.fin(a,b,order)) == True{} : Bool}) -> {a == b : Bool}:
  match a b order:
    case False{} False{} _: {==}
    case True{} True{} _: {==}
    case False{} True{} LT{}: Empty.absurd({False{} == True{} : Bool},Arithmetic.false_true(yes))
    case False{} True{} EQ{}: Empty.absurd({False{} == True{} : Bool},Arithmetic.false_true(yes))
    case False{} True{} GT{}: Empty.absurd({False{} == True{} : Bool},Arithmetic.false_true(yes))
    case True{} False{} LT{}: Empty.absurd({True{} == False{} : Bool},Arithmetic.false_true(yes))
    case True{} False{} EQ{}: Empty.absurd({True{} == False{} : Bool},Arithmetic.false_true(yes))
    case True{} False{} GT{}: Empty.absurd({True{} == False{} : Bool},Arithmetic.false_true(yes))

def word_equal(+n: Nat,+a: Word(n),+b: Word(n),+yes: {Cmp.is_eq(Word.cmp(n,a,b)) == True{} : Bool}) ->
  {a == b : Word(n)}:
  match n a b:
    case 0n WNil{} WNil{}: {==}
    case 1n++k WCon{+a_head,+a_tail} WCon{+b_head,+b_tail}:
      +order = Word.cmp(k,a_tail,b_tail)
      %heads(a_head,b_head,order,yes) :
        {WCon{a_head,a_tail} == WCon{_,b_tail} : Word(1n+k)}
      Equal.cong(Word(k),Word(1n+k),tail => WCon{a_head,tail},a_tail,b_tail,
        word_equal(k,a_tail,b_tail,tails(a_head,b_head,order,yes)))

def u32_equal(a: U32,b: U32,yes: {U32.is_eq(a,b) == True{} : Bool}) -> {a == b : U32}:
  U32{x} = a
  U32{y} = b
  Equal.cong(Word(32n),U32,w => U32{w},x,y,word_equal(32n,x,y,yes))

def option_equal(+ones: U32,+zeros: U32,+a: U32,+b: U32,+c: U32,+d: U32,
  yes: {U32.is_eq(a,c) == True{} : Bool},no: {U32.is_eq(b,d) == True{} : Bool}) ->
  {Upper.options(240n,U32.or(ones,a),U32.or(zeros,b)) ==
    Upper.options(240n,U32.or(ones,c),U32.or(zeros,d)) : +List<Upper.Byte>}:
  %u32_equal(a,c,yes) :
    {Upper.options(240n,U32.or(ones,a),U32.or(zeros,b)) == Upper.options(240n,U32.or(ones,_),U32.or(zeros,d)) : +List<Upper.Byte>}
  %u32_equal(b,d,no) :
    {Upper.options(240n,U32.or(ones,a),U32.or(zeros,b)) == Upper.options(240n,U32.or(ones,a),U32.or(zeros,_)) : +List<Upper.Byte>}
  {==}

def Laws.codec_roof_spectrum_same_schedule(a,b,ones,zeros,proof):
  match a b:
    case Nil{} Nil{}: {==}
    case Nil{} Con{_,_}:
      Empty.absurd({Bound.columns(a,ones,zeros) == Bound.columns(b,ones,zeros) : +List<+List<Upper.Byte>>},Arithmetic.false_true(proof))
    case Con{_,_} Nil{}:
      Empty.absurd({Bound.columns(a,ones,zeros) == Bound.columns(b,ones,zeros) : +List<+List<Upper.Byte>>},Arithmetic.false_true(proof))
    case Con{Count.Fixed{+a1,+a0},+tail} Con{Count.Fixed{+b1,+b0},+more}:
      +x = U32.shrn(a1,12n)
      +y = U32.shrn(a0,12n)
      +u = U32.shrn(b1,12n)
      +v = U32.shrn(b0,12n)
      +yes = U32.is_eq(x,u)
      +no = U32.is_eq(y,v)
      +rest = Spectrum.same_upper(tail,more)
      +lower = Eq.and_right(yes,Bool.and(no,rest),proof)
      +first = Upper.options(240n,U32.or(ones,x),U32.or(zeros,y))
      %option_equal(ones,zeros,x,y,u,v,Eq.and_left(yes,Bool.and(no,rest),proof),Eq.and_left(no,rest,lower)) :
        {Bound.columns(a,ones,zeros) == Con{_,Bound.columns(more,ones,zeros)} : +List<+List<Upper.Byte>>}
      Equal.cong(+List<+List<Upper.Byte>>,+List<+List<Upper.Byte>>,xs => Con{first,xs},Bound.columns(tail,ones,zeros),
        Bound.columns(more,ones,zeros),Laws.codec_roof_spectrum_same_schedule(tail,more,ones,zeros,Eq.and_right(no,rest,lower)))

def join_shift(+a: U32,+b: U32,+c: U32,+d: U32,
  heads: {U32.shrn(a,12n) == U32.shrn(c,12n) : U32},
  tails: {U32.shrn(b,12n) == U32.shrn(d,12n) : U32}) ->
  {U32.shrn(U32.or(a,b),12n) == U32.shrn(U32.or(c,d),12n) : U32}:
  %Equal.sym(U32,U32.shrn(U32.or(a,b),12n),U32.or(U32.shrn(a,12n),U32.shrn(b,12n)),Bits.u32_shrn_or(12n,a,b)) :
    {_ == U32.shrn(U32.or(c,d),12n) : U32}
  %Equal.sym(U32,U32.shrn(U32.or(c,d),12n),U32.or(U32.shrn(c,12n),U32.shrn(d,12n)),Bits.u32_shrn_or(12n,c,d)) :
    {U32.or(U32.shrn(a,12n),U32.shrn(b,12n)) == _ : U32}
  %heads : {U32.or(U32.shrn(a,12n),U32.shrn(b,12n)) == U32.or(_,U32.shrn(d,12n)) : U32}
  %tails : {U32.or(U32.shrn(a,12n),U32.shrn(b,12n)) == U32.or(U32.shrn(a,12n),_) : U32}
  {==}

def known(+a: +List<Count.Fixed>,+b: +List<Count.Fixed>,+yes_a: U32,+no_a: U32,+yes_b: U32,+no_b: U32,
  +same: {Spectrum.same_upper(a,b) == True{} : Bool},
  yes: {U32.shrn(yes_a,12n) == U32.shrn(yes_b,12n) : U32},
  no: {U32.shrn(no_a,12n) == U32.shrn(no_b,12n) : U32}) ->
  {Bound.known_rows(a,yes_a,no_a) == Bound.known_rows(b,yes_b,no_b) : Bound.Restriction}:
  match a b:
    case Nil{} Nil{}:
      %yes :
        {Bound.Restriction{U32.shrn(yes_a,12n),U32.shrn(no_a,12n)} == Bound.Restriction{_,U32.shrn(no_b,12n)} : Bound.Restriction}
      %no :
        {Bound.Restriction{U32.shrn(yes_a,12n),U32.shrn(no_a,12n)} == Bound.Restriction{U32.shrn(yes_a,12n),_} : Bound.Restriction}
      {==}
    case Nil{} Con{_,_}: Empty.absurd({Bound.known_rows(a,yes_a,no_a) == Bound.known_rows(b,yes_b,no_b) : Bound.Restriction},Arithmetic.false_true(same))
    case Con{_,_} Nil{}: Empty.absurd({Bound.known_rows(a,yes_a,no_a) == Bound.known_rows(b,yes_b,no_b) : Bound.Restriction},Arithmetic.false_true(same))
    case Con{Count.Fixed{+a1,+a0},+tail} Con{Count.Fixed{+b1,+b0},+rest}:
      +x = U32.shrn(a1,12n)
      +y = U32.shrn(a0,12n)
      +u = U32.shrn(b1,12n)
      +v = U32.shrn(b0,12n)
      +head_yes = U32.is_eq(x,u)
      +head_no = U32.is_eq(y,v)
      +next = Spectrum.same_upper(tail,rest)
      +lower = Eq.and_right(head_yes,Bool.and(head_no,next),same)
      known(tail,rest,U32.or(yes_a,a1),U32.or(no_a,a0),U32.or(yes_b,b1),U32.or(no_b,b0),Eq.and_right(head_no,next,lower),
        join_shift(yes_a,a1,yes_b,b1,yes,u32_equal(x,u,Eq.and_left(head_yes,Bool.and(head_no,next),same))),
        join_shift(no_a,a0,no_b,b0,no,u32_equal(y,v,Eq.and_left(head_no,next,lower))))

def Laws.codec_roof_spectrum_same_known(first,second,same):
  known(first,second,0,0,0,0,same,{==},{==})

def weighted(+schedule: +List<+List<Upper.Byte>>,+depth: Nat,+cap: Nat,+fuel: Nat,cache: Maybe<&1,Band.Cache>) ->
  {Spectrum.weighted(Spectrum.spectrum(schedule,depth,cap,fuel),cache,fuel) ==
    Bound.result(Merge.query_with(~Merge.scan_charged,~Merge.relaxed_key,cache,schedule,
      Merge.layout_limited(depth,2097152n),cap,fuel)) : Upper.Receipt}:
  match cache:
    case None{}: {==}
    case Some{_}: {==}

def load_exact(legal: Bool,+schedule: +List<+List<Upper.Byte>>,+depth: Nat,+cap: Nat,+fuel: Nat,
  base: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>) ->
  {Spectrum.evaluate(Spectrum.load(legal,schedule,depth,cap,fuel),base,key,fixed,fuel) ==
    Bound.result(Bound.scan_with(~Merge.scan_charged,legal,key,fixed,schedule,depth,cap,fuel)) : Upper.Receipt}:
  match legal:
    case False{}: {==}
    case True{}: weighted(schedule,depth,cap,fuel,Band.build(key,12n,fixed))

def scan(+key: Catalog.Key,+fixed: +List<Count.Fixed>,+schedule: +List<+List<Upper.Byte>>,+depth: Nat,+cap: Nat,+fuel: Nat) -> Upper.Receipt:
  Bound.result(Bound.scan_with(~Merge.scan_charged,List.all(&2,+List<Upper.Byte>,Upper.nonempty,schedule),key,fixed,schedule,depth,cap,fuel))

def leaf_exact(+first: +List<Count.Fixed>,+second: +List<Count.Fixed>,+base: Nat,+key: Catalog.Key,
  +cap: Nat,+fuel: Nat,+ones: U32,+zeros: U32,+depth: Nat,proof: {Spectrum.same_upper(first,second) == True{} : Bool}) ->
  {Spectrum.evaluate(Spectrum.load_leaf(first,ones,zeros,depth,cap,fuel),base,key,second,fuel) ==
    Bound.charged_leaf(Bound.RowQuery{key,second,cap,fuel},Bound.Restriction{ones,zeros},depth) : Upper.Receipt}:
  +options = Bound.columns(first,ones,zeros)
  %Laws.codec_roof_spectrum_same_schedule(first,second,ones,zeros,proof) :
    {Spectrum.evaluate(Spectrum.load_leaf(first,ones,zeros,depth,cap,fuel),base,key,second,fuel) ==
      scan(key,second,_,depth,cap,fuel) : Upper.Receipt}
  load_exact(List.all(&2,+List<Upper.Byte>,Upper.nonempty,options),options,depth,cap,fuel,base,key,second)

def uniform_exact(open: Bool,+base: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+fuel: Nat,
  -make: Unit -> Spectrum.Tree,-old: Unit -> Upper.Receipt,
  exact: {Spectrum.evaluate(make(Unit{}),base,key,fixed,fuel) == old(Unit{}) : Upper.Receipt}) ->
  {Spectrum.evaluate(Spectrum.uniform(open,make),base,key,fixed,fuel) == Bound.uniform(open,old) : Upper.Receipt}:
  match open:
    case False{}: {==}
    case True{}: exact

def correction_exact(+base: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+fuel: Nat,
  -whole: Spectrum.Tree,-empty: Spectrum.Tree,-full: Spectrum.Tree,-a: Upper.Receipt,-b: Upper.Receipt,-c: Upper.Receipt,
  rw: {Spectrum.evaluate(whole,base,key,fixed,fuel) == a : Upper.Receipt},
  re: {Spectrum.evaluate(empty,base,key,fixed,fuel) == b : Upper.Receipt},
  rf: {Spectrum.evaluate(full,base,key,fixed,fuel) == c : Upper.Receipt}) ->
  {Spectrum.evaluate(Spectrum.MixedRow{whole,empty,full},base,key,fixed,fuel) ==
    Bound.correct_at(base,a,_ => b,_ => c) : Upper.Receipt}:
  %rw :
    {Spectrum.evaluate(Spectrum.MixedRow{whole,empty,full},base,key,fixed,fuel) ==
      Bound.correct_at(base,_,_ => b,_ => c) : Upper.Receipt}
  %re :
    {Spectrum.evaluate(Spectrum.MixedRow{whole,empty,full},base,key,fixed,fuel) ==
      Bound.correct_at(base,Spectrum.evaluate(whole,base,key,fixed,fuel),_ => _,_ => c) : Upper.Receipt}
  %rf :
    {Spectrum.evaluate(Spectrum.MixedRow{whole,empty,full},base,key,fixed,fuel) ==
      Bound.correct_at(base,Spectrum.evaluate(whole,base,key,fixed,fuel),_ => Spectrum.evaluate(empty,base,key,fixed,fuel),_ => _) : Upper.Receipt}
  {==}

def ordinary(+rows: Nat,+key: Catalog.Key,+fixed: +List<Count.Fixed>,+cap: Nat,+fuel: Nat,+base: Nat,
  +known: Bound.Restriction,+ones: U32,+zeros: U32,+used: Nat) -> Upper.Receipt:
  Bound.correct_rows(~Bound.RowQuery,~Bound.charged_leaf,Bound.RowQuery{key,fixed,cap,fuel},base,rows,known,ones,zeros,used)

def Laws.codec_roof_spectrum_rows_exact(rows,first,second,base,key,cap,fuel,known,ones,zeros,used,same):
  match rows:
    case 0n: leaf_exact(first,second,base,key,cap,fuel,ones,zeros,Bound.depth_for(used),same)
    case 1n++k:
      Bound.Restriction{seen_ones,seen_zeros} = known
      +bit = U32.shln(1,k)
      +allow_empty = Bound.row_open(seen_ones,k)
      +allow_full = Bound.row_open(seen_zeros,k)
      +set_empty = U32.or(zeros,bit)
      +set_full = U32.or(ones,bit)
      -empty : Unit -> Spectrum.Tree = _ => Spectrum.prepare_rows(k,first,cap,fuel,known,ones,set_empty,1n+used)
      -full : Unit -> Spectrum.Tree = _ => Spectrum.prepare_rows(k,first,cap,fuel,known,set_full,zeros,1n+used)
      -old_empty : Unit -> Upper.Receipt = _ => ordinary(k,key,second,cap,fuel,base,known,ones,set_empty,1n+used)
      -old_full : Unit -> Upper.Receipt = _ => ordinary(k,key,second,cap,fuel,base,known,set_full,zeros,1n+used)
      correction_exact(base,key,second,fuel,Spectrum.prepare_rows(k,first,cap,fuel,known,ones,zeros,used),
        Spectrum.uniform(allow_empty,empty),Spectrum.uniform(allow_full,full),
        ordinary(k,key,second,cap,fuel,base,known,ones,zeros,used),Bound.uniform(allow_empty,old_empty),Bound.uniform(allow_full,old_full),
        Laws.codec_roof_spectrum_rows_exact(k,first,second,base,key,cap,fuel,known,ones,zeros,used,same),
        uniform_exact(allow_empty,base,key,second,fuel,empty,old_empty,
          Laws.codec_roof_spectrum_rows_exact(k,first,second,base,key,cap,fuel,known,ones,set_empty,1n+used,same)),
        uniform_exact(allow_full,base,key,second,fuel,full,old_full,
          Laws.codec_roof_spectrum_rows_exact(k,first,second,base,key,cap,fuel,known,set_full,zeros,1n+used,same)))

def Laws.codec_roof_spectrum_read_exact(first,second,base,key,cap,fuel,same):
  +known_first = Bound.known_rows(first,0,0)
  +known_second = Bound.known_rows(second,0,0)
  +tree = Spectrum.prepare_rows(7n,first,cap,fuel,known_first,0,0,0n)
  %Equal.sym(Bool,Spectrum.same_upper(first,second),True{},same) :
    {Spectrum.read_if(base,key,fuel,second,tree,_) == ordinary(7n,key,second,cap,fuel,base,known_second,0,0,0n) : Upper.Receipt}
  %Laws.codec_roof_spectrum_same_known(first,second,same) :
    {Spectrum.evaluate(tree,base,key,second,fuel) == ordinary(7n,key,second,cap,fuel,base,_,0,0,0n) : Upper.Receipt}
  Laws.codec_roof_spectrum_rows_exact(7n,first,second,base,key,cap,fuel,known_first,0,0,0n,same)

def open_exact(+cap: Nat,+prefix: +List<Bool>,+fuel: Nat,fits: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}) ->
  {Spectrum.open(Laws.key(cap),prefix,fuel) == Some{Laws.plan(cap,prefix,fuel)} : Maybe<&2,Spectrum.Plan>}:
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,prefix),200n),True{},fits) :
    {Spectrum.prepare_if(Laws.key(cap),cap,prefix,fuel,_) == Some{Laws.plan(cap,prefix,fuel)} : Maybe<&2,Spectrum.Plan>}
  {==}

def corrected_prefix(+quota: Nat,+cap: Nat,+prefix: +List<Bool>,+fuel: Nat,
  fits: {Nat.is_le(List.length(&2,Bool,prefix),200n) == True{} : Bool}) ->
  {ordinary(7n,Laws.key(cap),Upper.masks(10n,prefix),cap,fuel,1n+quota,Bound.known_rows(Upper.masks(10n,prefix),0,0),0,0,0n) ==
    Bound.corrected_charged_at(quota,Laws.key(cap),prefix,fuel) : Upper.Receipt}:
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,prefix),200n),True{},fits) :
    {ordinary(7n,Laws.key(cap),Upper.masks(10n,prefix),cap,fuel,1n+quota,Bound.known_rows(Upper.masks(10n,prefix),0,0),0,0,0n) ==
      Bound.charged_from(quota,Bound.charged_config(Laws.key(cap),_),prefix,fuel) : Upper.Receipt}
  {==}

def read_exact(+quota: Nat,+cap: Nat,+first: +List<Bool>,+second: +List<Bool>,+fuel: Nat,
  +fits: {Nat.is_le(List.length(&2,Bool,second),200n) == True{} : Bool},
  same: {Spectrum.same_upper(Upper.masks(10n,first),Upper.masks(10n,second)) == True{} : Bool}) ->
  {Spectrum.read_prefix_at(1n+quota,Laws.plan(cap,first,fuel),second,Nat.is_le(List.length(&2,Bool,second),200n)) ==
    Bound.corrected_charged_at(quota,Laws.key(cap),second,fuel) : Upper.Receipt}:
  +base : Nat = 1n+quota
  +key = Laws.key(cap)
  +plan = Laws.plan(cap,first,fuel)
  +target = Upper.masks(10n,second)
  %Equal.sym(Bool,Nat.is_le(List.length(&2,Bool,second),200n),True{},fits) :
    {Spectrum.read_prefix_at(base,plan,second,_) == Bound.corrected_charged_at(quota,key,second,fuel) : Upper.Receipt}
  Equal.trans(Upper.Receipt,Spectrum.read_fixed(base,plan,target),
    ordinary(7n,key,target,cap,fuel,base,Bound.known_rows(target,0,0),0,0,0n),
    Bound.corrected_charged_at(quota,key,second,fuel),
    Laws.codec_roof_spectrum_read_exact(Upper.masks(10n,first),target,base,key,cap,fuel,same),
    corrected_prefix(quota,cap,second,fuel,fits))

def Laws.codec_roof_spectrum_public_exact(quota,cap,first,second,fuel,first_fits,second_fits,same):
  (open_exact(cap,first,fuel,first_fits),
    read_exact(quota,cap,first,second,fuel,second_fits,same))

def Laws.codec_roof_spectrum_reject_mismatch(base,key,fuel,first,target,tree,mismatch):
  %Equal.sym(Bool,Spectrum.same_upper(first,target),False{},mismatch) :
    {Spectrum.read_if(base,key,fuel,target,tree,_) == Upper.Unsupported{} : Upper.Receipt}
  {==}

def u32_self(word: U32) -> {U32.is_eq(word,word) == True{} : Bool}:
  U32{bits} = word
  Eq.word_refl(32n,bits)

def Laws.codec_roof_spectrum_same_self(fixed):
  match fixed:
    case Nil{}: {==}
    case Con{Count.Fixed{ones,zeros},+tail}:
      +yes = U32.shrn(ones,12n)
      +no = U32.shrn(zeros,12n)
      %Equal.sym(Bool,U32.is_eq(yes,yes),True{},u32_self(yes)) :
        {Bool.and(_,Bool.and(U32.is_eq(no,no),Spectrum.same_upper(tail,tail))) == True{} : Bool}
      %Equal.sym(Bool,U32.is_eq(no,no),True{},u32_self(no)) :
        {Bool.and(_,Spectrum.same_upper(tail,tail)) == True{} : Bool}
      Laws.codec_roof_spectrum_same_self(tail)
