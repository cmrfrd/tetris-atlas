import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecRoofCorrectionGuardsLaws.bend as Laws
import ./CodecRoofCorrectionLaws.bend as Step
import ./CodecRoofPrefix.bend as Prefix
import ./CodecRoofRecursiveCorrection.bend as RowsProof
import ./CodecRoofRecursiveCorrectionLaws.bend as Rows
import ./CodecRoofUnion.bend as Union
import ./CodecWide.bend as Order
import ./Equality.bend as Eq
import ./Reflection.bend as BitEq

def compatible_bit(bit: Bool,yes: Bool,no: Bool,accepted: {Prefix.compatible(bit,yes,no) == True{} : Bool}) ->
  {Bool.and(yes,no) == False{} : Bool}:
  match bit yes no:
    case False{} True{} True{}: Empty.absurd({True{} == False{} : Bool},A.false_true(accepted))
    case True{} True{} True{}: Empty.absurd({True{} == False{} : Bool},A.false_true(accepted))
    case _ False{} _: {==}
    case _ True{} False{}: {==}

def observations_clear(+n: Nat,bits: Word(n),yes: Word(n),no: Word(n),+accepted: {Prefix.observations(n,bits,yes,no) == True{} : Bool}) ->
  {Cmp.is_eq(Word.cmp(n,Word.and(n,yes,no),Word.zero(n))) == True{} : Bool}:
  match n bits yes no:
    case 0n WNil{} WNil{} WNil{}: {==}
    case 1n++k WCon{+bit,+tail} WCon{+y,+ys} WCon{+z,+zs}:
      +head = Prefix.compatible(bit,y,z)
      +rest = Prefix.observations(k,tail,ys,zs)
      +cmp = Word.cmp(k,Word.and(k,ys,zs),Word.zero(k))
      +clear = compatible_bit(bit,y,z,Eq.and_left(head,rest,accepted))
      Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(Bool.and(y,z),False{},cmp)),Cmp.is_eq(cmp),True{},
        Equal.trans(Bool,Cmp.is_eq(Word.cmp.fin(Bool.and(y,z),False{},cmp)),Cmp.is_eq(Word.cmp.fin(False{},False{},cmp)),Cmp.is_eq(cmp),
          Equal.cong(Bool,Bool,b => Cmp.is_eq(Word.cmp.fin(b,False{},cmp)),Bool.and(y,z),False{},clear),Eq.cmp_equal_heads(False{},cmp)),
        observations_clear(k,tail,ys,zs,Eq.and_right(head,rest,accepted)))

def fits_clear(+bits: U32,+yes: U32,+no: U32,accepted: {Upper.matches(bits,yes,no) == True{} : Bool}) ->
  {Laws.clear(yes,no) == True{} : Bool}:
  match bits yes no:
    case U32{+w} U32{+y} U32{+n}:
      observations_clear(32n,w,y,n,Equal.trans(Bool,Prefix.observations(32n,w,y,n),Prefix.matches_word(32n,w,y,n),True{},
        Equal.sym(Bool,Prefix.matches_word(32n,w,y,n),Prefix.observations(32n,w,y,n),Prefix.observations_match(32n,w,y,n)),accepted))

def only_if_fits(+bits: U32,+yes: U32,+no: U32,+tail: +List<Upper.Byte>,hit: Bool,
  exact: {Upper.matches(bits,yes,no) == hit : Bool},
  ready: {Upper.nonempty(Upper.keep_byte(hit,bits,tail)) == True{} : Bool},
  later: {Upper.nonempty(tail) == True{} : Bool} -> {Laws.clear(yes,no) == True{} : Bool}) ->
  {Laws.clear(yes,no) == True{} : Bool}:
  match hit:
    case False{}: later(ready)
    case True{}: fits_clear(bits,yes,no,exact)

def options_clear(left: Nat,+yes: U32,+no: U32,ready: {Upper.nonempty(Upper.options(left,yes,no)) == True{} : Bool}) ->
  {Laws.clear(yes,no) == True{} : Bool}:
  match left:
    case 0n: Empty.absurd({Laws.clear(yes,no) == True{} : Bool},A.false_true(ready))
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      only_if_fits(bits,yes,no,Upper.options(k,yes,no),Upper.matches(bits,yes,no),{==},ready,
        reached => options_clear(k,yes,no,reached))

def clear_comm(+a: U32,+b: U32) -> {Laws.clear(a,b) == Laws.clear(b,a) : Bool}:
  Equal.cong(U32,Bool,U32.is_zero,U32.and(a,b),U32.and(b,a),BitEq.u32_and_comm(a,b))

def clear_join(+a: U32,+b: U32,+mask: U32) ->
  {Laws.clear(U32.or(a,b),mask) == Bool.and(Laws.clear(a,mask),Laws.clear(b,mask)) : Bool}:
  +joined = Laws.clear(mask,U32.or(a,b))
  +left = Laws.clear(mask,a)
  +right = Laws.clear(mask,b)
  Equal.trans(Bool,Laws.clear(U32.or(a,b),mask),joined,Bool.and(Laws.clear(a,mask),Laws.clear(b,mask)),clear_comm(U32.or(a,b),mask),
    Equal.trans(Bool,joined,Bool.and(left,right),Bool.and(Laws.clear(a,mask),Laws.clear(b,mask)),
      Union.both_forbidden(mask,a,b),Union.and_eq(left,right,Laws.clear(a,mask),Laws.clear(b,mask),clear_comm(mask,a),clear_comm(mask,b))))

def no_prefix_conflict(+yes: U32,+no: U32,+required: U32,+forbidden: U32,
  all: {Laws.clear(U32.or(required,yes),U32.or(forbidden,no)) == True{} : Bool}) ->
  Laws.Compatible(required,forbidden,Bound.Restriction{yes,no}):
  +joined = U32.or(required,yes)
  +one = Laws.clear(joined,forbidden)
  +two = Laws.clear(joined,no)
  +pair = Equal.trans(Bool,Bool.and(one,two),Laws.clear(joined,U32.or(forbidden,no)),True{},
    Equal.sym(Bool,Laws.clear(joined,U32.or(forbidden,no)),Bool.and(one,two),Union.both_forbidden(joined,forbidden,no)),all)
  +want = Laws.clear(yes,forbidden)
  +other = Laws.clear(required,no)
  (Eq.and_right(Laws.clear(required,forbidden),want,
      Equal.trans(Bool,Bool.and(Laws.clear(required,forbidden),want),one,True{},
        Equal.sym(Bool,one,Bool.and(Laws.clear(required,forbidden),want),clear_join(required,yes,forbidden)),Eq.and_left(one,two,pair))),
   Eq.and_left(other,Laws.clear(yes,no),
      Equal.trans(Bool,Bool.and(other,Laws.clear(yes,no)),two,True{},
        Equal.sym(Bool,two,Bool.and(other,Laws.clear(yes,no)),clear_join(required,yes,no)),Eq.and_right(one,two,pair))))

def list_gate(head: +List<Upper.Byte>,+tail: +List<+List<Upper.Byte>>,
  known: {List.all(&2,+List<Upper.Byte>,Upper.nonempty,Con{head,tail}) == True{} : Bool}) ->
  {Upper.nonempty(head) == True{} : Bool} & {List.all(&2,+List<Upper.Byte>,Upper.nonempty,tail) == True{} : Bool}:
  match head:
    case Nil{}: Empty.absurd({False{} == True{} : Bool} & {List.all(&2,+List<Upper.Byte>,Upper.nonempty,tail) == True{} : Bool},A.false_true(known))
    case Con{_,_}: ({==},known)

def extend_seen(+ones: U32,+zeros: U32,+yes: U32,+no: U32,+required: U32,+forbidden: U32,
  prior: Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(ones,12n),U32.shrn(zeros,12n)}),
  next: Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(yes,12n),U32.shrn(no,12n)})) ->
  Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(U32.or(ones,yes),12n),U32.shrn(U32.or(zeros,no),12n)}):
  (lo,lz) = prior
  (hi,hz) = next
  +a = U32.shrn(ones,12n)
  +b = U32.shrn(yes,12n)
  +c = U32.shrn(zeros,12n)
  +d = U32.shrn(no,12n)
  %Equal.sym(U32,U32.shrn(U32.or(ones,yes),12n),U32.or(a,b),Bits.u32_shrn_or(12n,ones,yes)) :
    Laws.Compatible(required,forbidden,Bound.Restriction{_,U32.shrn(U32.or(zeros,no),12n)})
  %Equal.sym(U32,U32.shrn(U32.or(zeros,no),12n),U32.or(c,d),Bits.u32_shrn_or(12n,zeros,no)) :
    Laws.Compatible(required,forbidden,Bound.Restriction{U32.or(a,b),_})
  (Equal.trans(Bool,Laws.clear(U32.or(a,b),forbidden),Bool.and(Laws.clear(a,forbidden),Laws.clear(b,forbidden)),True{},
      clear_join(a,b,forbidden),Union.and_eq(Laws.clear(a,forbidden),Laws.clear(b,forbidden),True{},True{},lo,hi)),
   Equal.trans(Bool,Laws.clear(required,U32.or(c,d)),Bool.and(Laws.clear(required,c),Laws.clear(required,d)),True{},
      Union.both_forbidden(required,c,d),Union.and_eq(Laws.clear(required,c),Laws.clear(required,d),True{},True{},lz,hz)))

def continue_seen(+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,+yes: U32,+no: U32,+required: U32,+forbidden: U32,
  prior: Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(ones,12n),U32.shrn(zeros,12n)}),
  ready: {Upper.nonempty(Upper.options(240n,U32.or(required,U32.shrn(yes,12n)),U32.or(forbidden,U32.shrn(no,12n)))) == True{} : Bool}
    & {Laws.allowed(fixed,required,forbidden) == True{} : Bool},
  next: Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(U32.or(ones,yes),12n),U32.shrn(U32.or(zeros,no),12n)}) ->
    {Laws.allowed(fixed,required,forbidden) == True{} : Bool} ->
    Laws.Compatible(required,forbidden,Bound.known_rows(fixed,U32.or(ones,yes),U32.or(zeros,no)))) ->
  Laws.Compatible(required,forbidden,Bound.known_rows(fixed,U32.or(ones,yes),U32.or(zeros,no))):
  (head,tail) = ready
  +y = U32.shrn(yes,12n)
  +n = U32.shrn(no,12n)
  next(extend_seen(ones,zeros,yes,no,required,forbidden,prior,
    no_prefix_conflict(y,n,required,forbidden,options_clear(240n,U32.or(required,y),U32.or(forbidden,n),head))),tail)

def collect_seen(fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,+required: U32,+forbidden: U32,
  prior: Laws.Compatible(required,forbidden,Bound.Restriction{U32.shrn(ones,12n),U32.shrn(zeros,12n)}),
  ready: {Laws.allowed(fixed,required,forbidden) == True{} : Bool}) ->
  Laws.Compatible(required,forbidden,Bound.known_rows(fixed,ones,zeros)):
  match fixed:
    case Nil{}: prior
    case Con{Count.Fixed{+yes,+no},+rest}:
      continue_seen(rest,ones,zeros,yes,no,required,forbidden,prior,
        list_gate(Upper.options(240n,U32.or(required,U32.shrn(yes,12n)),U32.or(forbidden,U32.shrn(no,12n))),
          Bound.columns(rest,required,forbidden),ready),
        next => tail => collect_seen(rest,U32.or(ones,yes),U32.or(zeros,no),required,forbidden,next,tail))

def clear_zero(mask: U32) -> {Laws.clear(mask,0) == True{} : Bool}:
  U32{+word} = mask
  Equal.cong(Word(32n),Bool,w => U32.is_zero(U32{w}),
    Word.and(32n,word,Word.zero(32n)),Word.zero(32n),Bits.and_zero_right(32n,word))

def Laws.codec_roof_forced_options_compatible(fixed,required,forbidden,ready):
  collect_seen(fixed,0,0,required,forbidden,
    (Equal.trans(Bool,Laws.clear(0,forbidden),Laws.clear(forbidden,0),True{},clear_comm(0,forbidden),clear_zero(forbidden)),
     clear_zero(required)),ready)

def false_right(a: Bool) -> {Bool.and(a,False{}) == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}: {==}

def deny_join(+joined: Bool,+a: Bool,+b: Bool,
  split: {joined == Bool.and(a,b) : Bool},closed: {b == False{} : Bool}) ->
  {joined == False{} : Bool}:
  Equal.trans(Bool,joined,Bool.and(a,b),False{},split,
    Equal.trans(Bool,Bool.and(a,b),Bool.and(a,False{}),False{},
      Equal.cong(Bool,Bool,q => Bool.and(a,q),b,False{},closed),false_right(a)))

def force_empty(+required: U32,+forbidden: U32,+row: Nat,known: Bound.Restriction,
  closed: {Bound.row_open(Rows.seen_ones(known),row) == False{} : Bool}) ->
  Laws.Conflict(required,U32.or(forbidden,U32.shln(1,row)),known):
  Bound.Restriction{+seen,_} = known
  +bit = U32.shln(1,row)
  Inl{deny_join(Laws.clear(seen,U32.or(forbidden,bit)),Laws.clear(seen,forbidden),Laws.clear(seen,bit),
    Union.both_forbidden(seen,forbidden,bit),closed)}

def force_full(+required: U32,+forbidden: U32,+row: Nat,known: Bound.Restriction,
  closed: {Bound.row_open(Rows.seen_zeros(known),row) == False{} : Bool}) ->
  Laws.Conflict(U32.or(required,U32.shln(1,row)),forbidden,known):
  Bound.Restriction{_,+seen} = known
  +bit = U32.shln(1,row)
  Inr{deny_join(Laws.clear(U32.or(required,bit),seen),Laws.clear(required,seen),Laws.clear(bit,seen),
    clear_join(required,bit,seen),Equal.trans(Bool,Laws.clear(bit,seen),Laws.clear(seen,bit),False{},clear_comm(bit,seen),closed))}

def contradiction(+required: U32,+forbidden: U32,known: Bound.Restriction,
  conflict: Laws.Conflict(required,forbidden,known),compatible: Laws.Compatible(required,forbidden,known)) -> Empty:
  Bound.Restriction{+ones,+zeros} = known
  match conflict:
    case Inl{clash}:
      (left,_) = compatible
      A.false_true(Equal.trans(Bool,False{},Laws.clear(ones,forbidden),True{},Equal.sym(Bool,Laws.clear(ones,forbidden),False{},clash),left))
    case Inr{clash}:
      (_,right) = compatible
      A.false_true(Equal.trans(Bool,False{},Laws.clear(required,zeros),True{},Equal.sym(Bool,Laws.clear(required,zeros),False{},clash),right))

def no_schedule(ready: Bool,impossible: {ready == True{} : Bool} -> Empty) -> {ready == False{} : Bool}:
  match ready:
    case False{}: {==}
    case True{}: Empty.absurd({True{} == False{} : Bool},impossible({==}))

def run_zero(~scan: Merge.StageScan(),+key: Catalog.Key,+fixed: +List<Count.Fixed>,+required: U32,+forbidden: U32,+depth: Nat,+cap: Nat,+fuel: Nat,
  absent: {Laws.allowed(fixed,required,forbidden) == False{} : Bool}) ->
  {Bound.measure_with(~scan,key,fixed,Bound.Restriction{required,forbidden},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  Equal.cong(Bool,Merge.Report,ready => Bound.scan_with(~scan,ready,key,fixed,Bound.columns(fixed,required,forbidden),depth,cap,fuel),
    Laws.allowed(fixed,required,forbidden),False{},absent)

def conflict_measure_with(~scan: Merge.StageScan(),+key: Catalog.Key,+fixed: +List<Count.Fixed>,+required: U32,+forbidden: U32,+depth: Nat,+cap: Nat,+fuel: Nat,
  conflict: Laws.Conflict(required,forbidden,Bound.known_rows(fixed,0,0))) ->
  {Bound.measure_with(~scan,key,fixed,Bound.Restriction{required,forbidden},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  run_zero(~scan,key,fixed,required,forbidden,depth,cap,fuel,no_schedule(Laws.allowed(fixed,required,forbidden),
    ready => contradiction(required,forbidden,Bound.known_rows(fixed,0,0),conflict,
      Laws.codec_roof_forced_options_compatible(fixed,required,forbidden,ready))))

def conflict_measure(+key: Catalog.Key,+fixed: +List<Count.Fixed>,+required: U32,+forbidden: U32,+depth: Nat,+cap: Nat,+fuel: Nat,
  conflict: Laws.Conflict(required,forbidden,Bound.known_rows(fixed,0,0))) ->
  {Bound.measure(key,fixed,Bound.Restriction{required,forbidden},depth,cap,fuel) ==
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}} : Merge.Report}:
  conflict_measure_with(~Merge.scan_layer(~Weights.add,~Merge.relaxed_key),key,fixed,required,forbidden,depth,cap,fuel,conflict)

def Laws.codec_roof_blocked_empty_measure(key,fixed,required,forbidden,row,depth,cap,fuel,closed):
  conflict_measure(key,fixed,required,U32.or(forbidden,U32.shln(1,row)),depth,cap,fuel,
    force_empty(required,forbidden,row,Bound.known_rows(fixed,0,0),closed))

def Laws.codec_roof_blocked_full_measure(key,fixed,required,forbidden,row,depth,cap,fuel,closed):
  conflict_measure(key,fixed,U32.or(required,U32.shln(1,row)),forbidden,depth,cap,fuel,
    force_full(required,forbidden,row,Bound.known_rows(fixed,0,0),closed))

def deny_extension(+joined: Bool,+a: Bool,+b: Bool,
  split: {joined == Bool.and(a,b) : Bool},closed: {a == False{} : Bool}) ->
  {joined == False{} : Bool}:
  Equal.trans(Bool,joined,Bool.and(a,b),False{},split,Equal.cong(Bool,Bool,q => Bool.and(q,b),a,False{},closed))

def add_forbidden(+required: U32,+forbidden: U32,+extra: U32,known: Bound.Restriction,
  conflict: Laws.Conflict(required,forbidden,known)) -> Laws.Conflict(required,U32.or(forbidden,extra),known):
  Bound.Restriction{+ones,_} = known
  match conflict:
    case Inl{clash}: Inl{deny_extension(Laws.clear(ones,U32.or(forbidden,extra)),Laws.clear(ones,forbidden),Laws.clear(ones,extra),
      Union.both_forbidden(ones,forbidden,extra),clash)}
    case Inr{clash}: Inr{clash}

def add_required(+required: U32,+forbidden: U32,+extra: U32,known: Bound.Restriction,
  conflict: Laws.Conflict(required,forbidden,known)) -> Laws.Conflict(U32.or(required,extra),forbidden,known):
  Bound.Restriction{_,+zeros} = known
  match conflict:
    case Inl{clash}: Inl{clash}
    case Inr{clash}: Inr{deny_extension(Laws.clear(U32.or(required,extra),zeros),Laws.clear(required,zeros),Laws.clear(extra,zeros),
      clear_join(required,extra,zeros),clash)}

def zero_leaf(+query: Bound.RowQuery,+required: U32,+forbidden: U32,+depth: Nat,
  conflict: Laws.Conflict(required,forbidden,Bound.row_known(query))) ->
  {Bound.row_leaf(query,Bound.Restriction{required,forbidden},depth) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}:
  Bound.RowQuery{+key,+fixed,+cap,+fuel} = query
  Equal.cong(Merge.Report,Upper.Receipt,Bound.result,Bound.measure(key,fixed,Bound.Restriction{required,forbidden},depth,cap,fuel),
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}},conflict_measure(key,fixed,required,forbidden,depth,cap,fuel,conflict))

def charged_zero_leaf(+query: Bound.RowQuery,+required: U32,+forbidden: U32,+depth: Nat,
  conflict: Laws.Conflict(required,forbidden,Bound.row_known(query))) ->
  {Bound.charged_leaf(query,Bound.Restriction{required,forbidden},depth) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}:
  Bound.RowQuery{+key,+fixed,+cap,+fuel} = query
  Equal.cong(Merge.Report,Upper.Receipt,Bound.result,Bound.measure_with(~Merge.scan_charged,key,fixed,Bound.Restriction{required,forbidden},depth,cap,fuel),
    Merge.Report{Upper.Exact{Digits.NumberZero{}},0n,Merge.Size{0n,0n}},
    conflict_measure_with(~Merge.scan_charged,key,fixed,required,forbidden,depth,cap,fuel,conflict))

def Laws.codec_roof_charged_conflicting_leaf_zero():
  charged_zero_leaf

def zero_uniform(open: Bool,-next: Unit -> Upper.Receipt,zero: {next(Unit{}) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}) ->
  {Bound.uniform(open,next) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}:
  match open:
    case False{}: {==}
    case True{}: zero

def zeros_correct(+base: Nat,+whole: Upper.Receipt,+empty: Upper.Receipt,+full: Upper.Receipt,
  whole_zero: {whole == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt},
  empty_zero: {empty == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt},
  full_zero: {full == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}) ->
  {Bound.correct_at(base,whole,_ => empty,_ => full) == Upper.Exact{Digits.NumberZero{}} : Upper.Receipt}:
  +z : Upper.Receipt = Upper.Exact{Digits.NumberZero{}}
  %Equal.sym(Upper.Receipt,whole,z,whole_zero) : {Bound.correct_at(base,_,_ => empty,_ => full) == z : Upper.Receipt}
  %Equal.sym(Upper.Receipt,empty,z,empty_zero) : {Bound.correct_at(base,z,_ => _,_ => full) == z : Upper.Receipt}
  %Equal.sym(Upper.Receipt,full,z,full_zero) : {Bound.correct_at(base,z,_ => z,_ => _) == z : Upper.Receipt}
  {==}

def Laws.codec_roof_conflicting_correction_zero(context,base,rows,required,forbidden,fixed_rows,conflict):
  match rows:
    case 0n: zero_leaf(context,required,forbidden,Bound.depth_for(fixed_rows),conflict)
    case 1n++k:
      +known = Bound.row_known(context)
      +bit = U32.shln(1,k)
      +y = U32.or(required,bit)
      +n = U32.or(forbidden,bit)
      +try_empty = Bound.row_open(Rows.seen_ones(known),k)
      +try_full = Bound.row_open(Rows.seen_zeros(known),k)
      +whole = Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,required,forbidden,fixed_rows)
      +empty = Bound.uniform(try_empty,_ => Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,required,n,1n+fixed_rows))
      +full = Bound.uniform(try_full,_ => Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,y,forbidden,1n+fixed_rows))
      Equal.trans(Upper.Receipt,Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,1n+k,known,required,forbidden,fixed_rows),
        Bound.correct_at(base,whole,_ => empty,_ => full),Upper.Exact{Digits.NumberZero{}},
        RowsProof.row_step(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,required,forbidden,fixed_rows),
        zeros_correct(base,whole,empty,full,Laws.codec_roof_conflicting_correction_zero(context,base,k,required,forbidden,fixed_rows,conflict),
          zero_uniform(try_empty,_ => Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,required,n,1n+fixed_rows),
            Laws.codec_roof_conflicting_correction_zero(context,base,k,required,n,1n+fixed_rows,add_forbidden(required,forbidden,bit,known,conflict))),
          zero_uniform(try_full,_ => Bound.correct_rows(~Bound.RowQuery,~Bound.row_leaf,context,base,k,known,y,forbidden,1n+fixed_rows),
            Laws.codec_roof_conflicting_correction_zero(context,base,k,y,forbidden,1n+fixed_rows,add_required(required,forbidden,bit,known,conflict)))))


def zero_count(+base: Nat,+count: Nat,proof: Step.Sound(base,count,Upper.Exact{Digits.NumberZero{}})) ->
  {count == 0n : Nat}:
  (measured,_) = proof
  Equal.sym(Nat,0n,count,measured)

def absent_count(+kept: Nat,+whole: Nat,+lost: Nat,
  split: {whole == Nat.add(kept,lost) : Nat},all_zero: {whole == 0n : Nat}) ->
  {kept == 0n : Nat}:
  +together = Nat.add(kept,lost)
  +at_most = A.le_right(kept,together,whole,Equal.sym(Nat,whole,together,split),Order.le_append(kept,lost))
  A.le_antisymm(kept,0n,A.le_right(kept,whole,0n,all_zero,at_most),A.zero_le(kept))

def model_void(~leaf: Bound.RowLeaf(~Bound.RowQuery),~zero: Laws.ZeroLeaf(~leaf),~count: Rows.Count(~Bound.RowQuery),~partition: Rows.Partition(~Bound.RowQuery,~count),~quota: Nat,
  ~context: Bound.RowQuery,~leaf_sound: Rows.LeafSound(~Bound.RowQuery,~count,~leaf,quota,context),
  rows: Nat,+required: U32,+forbidden: U32,+within: {Nat.is_le(rows,7n) == True{} : Bool},
  conflict: Laws.Conflict(required,forbidden,Bound.row_known(context))) ->
  {count(context,rows,required,forbidden) == 0n : Nat}:
  match rows:
    case 0n:
      +base : Nat = 1n+quota
      +n = count(context,0n,required,forbidden)
      +receipt = leaf(context,Bound.Restriction{required,forbidden},Bound.depth_for(0n))
      +z : Upper.Receipt = Upper.Exact{Digits.NumberZero{}}
      zero_count(base,n,RowsProof.sound_result(base,n,z,receipt,
        Equal.sym(Upper.Receipt,receipt,z,zero(context,required,forbidden,Bound.depth_for(0n),conflict)),
        leaf_sound(required,forbidden,0n)))
    case 1n++k:
      +bit = U32.shln(1,k)
      +lost = Nat.add(count(context,k,required,U32.or(forbidden,bit)),count(context,k,U32.or(required,bit),forbidden))
      absent_count(count(context,1n+k,required,forbidden),count(context,k,required,forbidden),lost,
        partition(context,k,required,forbidden,within),
        model_void(~leaf,~zero,~count,~partition,~quota,~context,~leaf_sound,k,required,forbidden,A.le_step(k,6n,within),conflict))

def Laws.codec_roof_corrected_with_leaf_counts(leaf,zero,count,partition,quota,key,fixed,cap,fuel,leaf_sound,enough):
  +context : Bound.RowQuery = Bound.RowQuery{key,fixed,cap,fuel}
  Rows.codec_roof_recursive_correction_sound(~Bound.RowQuery,~leaf,~count,~Bound.row_known,~partition,~quota,~context,
    ~(row => required => forbidden => within => closed =>
      model_void(~leaf,~zero,~count,~partition,~quota,~context,~leaf_sound,row,required,U32.or(forbidden,U32.shln(1,row)),A.le_step(row,6n,within),
        force_empty(required,forbidden,row,Bound.row_known(context),closed))),
    ~(row => required => forbidden => within => closed =>
      model_void(~leaf,~zero,~count,~partition,~quota,~context,~leaf_sound,row,U32.or(required,U32.shln(1,row)),forbidden,A.le_step(row,6n,within),
        force_full(required,forbidden,row,Bound.row_known(context),closed))),
    ~leaf_sound,7n,0,0,0n,enough,{==})

def Laws.codec_roof_corrected_from_leaf_counts(count,partition,quota,key,fixed,cap,fuel,leaf_sound,enough):
  Laws.codec_roof_corrected_with_leaf_counts(~Bound.row_leaf,~zero_leaf,~count,~partition,~quota,~key,~fixed,~cap,~fuel,~leaf_sound,enough)
