import Base
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofWeights.bend as Weights
import ./Arithmetic.bend as A
import ./CodecHistogram.bend as HistogramProof
import ./CodecHistogramLaws.bend as Hist
import ./WordEquality.bend as W
import ./CodecRoofSpanLaws.bend as Laws

def enter(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +left: Nat, +at: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered,
  -table: Array<Merge.Slot>, +head: Merge.Slot,
  read: {Array.get(Merge.Slot,table,at) == (table,head) : Array<Merge.Slot> & Merge.Slot}) ->
  {Laws.scan(~join,~project,left,at,options,step,state,table) ==
    Merge.traverse(~join,~project,left,at,options,step,state,(table,head)) : Merge.Metered}:
  Equal.cong(Array<Merge.Slot> & Merge.Slot,Merge.Metered,entry => Merge.traverse(~join,~project,left,at,options,step,state,entry),
    Array.get(Merge.Slot,table,at),(table,head),read)

def scan_nil(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +options: +List<Groups.Choice>, +step: Merge.ScanStep, state: Merge.Metered) ->
  {state == Laws.fold(~join,~project,[],options,step,state) : Merge.Metered}:
  match state:
    case Merge.Running{_,_}: {==}
    case Merge.Full{_,_}: {==}
    case Merge.FuelOut{_}: {==}

def with_head(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +tail: +List<Merge.Slot>, +head: Merge.Slot, +address: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered, -table: Array<Merge.Slot>,
  read: {Array.get(Merge.Slot,table,address) == (table,head) : Array<Merge.Slot> & Merge.Slot},
  after: {Merge.traverse(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,(table,head)) ==
    Laws.fold(~join,~project,Con{head,tail},options,step,state) : Merge.Metered}) ->
  {Laws.scan(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,table) == Laws.fold(~join,~project,Con{head,tail},options,step,state) : Merge.Metered}:
  +length = List.length(&2,Merge.Slot,tail)
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,table),
    Merge.traverse(~join,~project,length,address,options,step,state,(table,head)),Laws.fold(~join,~project,Con{head,tail},options,step,state),
    enter(~join,~project,length,address,options,step,state,table,head,read),after)

def only_head(-table: Array<Merge.Slot>, +address: U32, +head: Merge.Slot, reads: Laws.Reads(table,address,Con{head,[]})) ->
  {Array.get(Merge.Slot,table,address) == (table,head) : Array<Merge.Slot> & Merge.Slot}:
  (here,_) = reads
  here

def more(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +tail: +List<Merge.Slot>, +head: Merge.Slot, +address: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered, -table: Array<Merge.Slot>,
  reads: Laws.Reads(table,address,Con{head,tail}),
  next: @rest: Laws.Reads(table,U32.add(address,1),tail) ->
    {Merge.traverse(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,(table,head)) ==
      Laws.fold(~join,~project,Con{head,tail},options,step,state) : Merge.Metered}) ->
  {Laws.scan(~join,~project,List.length(&2,Merge.Slot,tail),address,options,step,state,table) == Laws.fold(~join,~project,Con{head,tail},options,step,state) : Merge.Metered}:
  (here,rest) = reads
  with_head(~join,~project,tail,head,address,options,step,state,table,here,next(rest))

def Laws.codec_roof_native_scan_reads(join,project,tail,head,address,options,step,state,table,reads):
  match tail state:
    case Nil{} Merge.Running{remaining,target}:
      with_head(~join,~project,[],head,address,options,step,Merge.Running{remaining,target},table,only_head(table,address,head,reads),
        scan_nil(~join,~project,options,step,Merge.from_slot(~join,~project,head,options,step,Merge.Running{remaining,target})))
    case Nil{} Merge.Full{_,_}: {==}
    case Nil{} Merge.FuelOut{_}: {==}
    case Con{_,_} Merge.Full{_,_}: {==}
    case Con{_,_} Merge.FuelOut{_}: {==}
    case Con{+next,+rest} Merge.Running{+remaining,target}:
      more(~join,~project,Con{next,rest},head,address,options,step,Merge.Running{remaining,target},table,reads,
        rest_reads => Laws.codec_roof_native_scan_reads(~join,~project,rest,next,U32.add(address,1),options,step,
          Merge.from_slot(~join,~project,head,options,step,Merge.Running{remaining,target}),table,rest_reads))

def skip_head(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +prefix: Nat, +left: Nat, +at: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, +remaining: Nat, -target: Merge.Target, -table: Array<Merge.Slot>,
  -destination: Merge.Metered, reads: Laws.OpenReads(table,at,1n+prefix),
  next: @rest: Laws.OpenReads(table,U32.add(at,1),prefix) ->
    {Laws.scan(~join,~project,Nat.add(prefix,left),U32.add(at,1),options,step,Merge.Running{remaining,target},table) ==
      destination : Merge.Metered}) ->
  {Laws.scan(~join,~project,Nat.add(1n+prefix,left),at,options,step,Merge.Running{remaining,target},table) ==
    destination : Merge.Metered}:
  (first,rest) = reads
  +length : Nat = 1n+Nat.add(prefix,left)
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,length,at,options,step,Merge.Running{remaining,target},table),
    Laws.scan(~join,~project,Nat.add(prefix,left),U32.add(at,1),options,step,Merge.Running{remaining,target},table),
    destination,
    enter(~join,~project,length,at,options,step,Merge.Running{remaining,target},table,Merge.Open{},first),next(rest))

def Laws.codec_roof_native_scan_skip_prefix(join,project,prefix,left,at,options,step,state,table,reads):
  match prefix:
    case 0n: {==}
    case 1n++k:
      match left state:
        case 0n Merge.Full{_,_}: {==}
        case 1n+_ Merge.Full{_,_}: {==}
        case 0n Merge.FuelOut{_}: {==}
        case 1n+_ Merge.FuelOut{_}: {==}
        case _ Merge.Running{+remaining,target}:
          skip_head(~join,~project,k,left,at,options,step,remaining,target,table,
            Laws.scan(~join,~project,left,Laws.advance(1n+k,at),options,step,Merge.Running{remaining,target},table),reads,
            rest => Laws.codec_roof_native_scan_skip_prefix(~join,~project,k,left,U32.add(at,1),options,step,Merge.Running{remaining,target},table,rest))


def only_open(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +left: Nat, +at: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered, -table: Array<Merge.Slot>,
  reads: Laws.OpenReads(table,at,1n+left),
  rest: @more: Laws.OpenReads(table,U32.add(at,1),left) ->
    {Merge.traverse(~join,~project,left,at,options,step,state,(table,Merge.Open{})) == state : Merge.Metered}) ->
  {Laws.scan(~join,~project,left,at,options,step,state,table) == state : Merge.Metered}:
  (first,more) = reads
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,left,at,options,step,state,table),
    Merge.traverse(~join,~project,left,at,options,step,state,(table,Merge.Open{})),state,
    enter(~join,~project,left,at,options,step,state,table,Merge.Open{},first),rest(more))

def Laws.codec_roof_native_empty_scan(join,project,left,at,options,step,state,table,reads):
  match left state:
    case 0n Merge.Running{remaining,target}:
      only_open(~join,~project,0n,at,options,step,Merge.Running{remaining,target},table,reads,_ => {==})
    case 1n++k Merge.Running{+remaining,target}:
      only_open(~join,~project,1n+k,at,options,step,Merge.Running{remaining,target},table,reads,
        rest => Laws.codec_roof_native_empty_scan(~join,~project,k,U32.add(at,1),options,step,Merge.Running{remaining,target},table,rest))
    case 0n Merge.Full{_,_}: {==}
    case 0n Merge.FuelOut{_}: {==}
    case 1n+_ Merge.Full{_,_}: {==}
    case 1n+_ Merge.FuelOut{_}: {==}

def compare_same_read(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +tail: +List<Merge.Slot>, +head: Merge.Slot,
  +after: Nat, +at: U32, +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered, -table: Array<Merge.Slot>,
  reads: Laws.Reads(table,at,Con{head,tail}),
  rest: @more: Laws.Reads(table,U32.add(at,1),tail) ->
    {Merge.traverse(~join,~project,Nat.add(List.length(&2,Merge.Slot,tail),after),at,options,step,state,(table,head)) ==
      Merge.traverse(~join,~project,List.length(&2,Merge.Slot,tail),at,options,step,state,(table,head)) : Merge.Metered}) ->
  {Laws.scan(~join,~project,Nat.add(List.length(&2,Merge.Slot,tail),after),at,options,step,state,table) ==
    Laws.scan(~join,~project,List.length(&2,Merge.Slot,tail),at,options,step,state,table) : Merge.Metered}:
  (+first,more) = reads
  +small = List.length(&2,Merge.Slot,tail)
  +large = Nat.add(small,after)
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,large,at,options,step,state,table),
    Merge.traverse(~join,~project,large,at,options,step,state,(table,head)),Laws.scan(~join,~project,small,at,options,step,state,table),
    enter(~join,~project,large,at,options,step,state,table,head,first),
    Equal.trans(Merge.Metered,Merge.traverse(~join,~project,large,at,options,step,state,(table,head)),
      Merge.traverse(~join,~project,small,at,options,step,state,(table,head)),Laws.scan(~join,~project,small,at,options,step,state,table),
      rest(more),Equal.sym(Merge.Metered,Laws.scan(~join,~project,small,at,options,step,state,table),
        Merge.traverse(~join,~project,small,at,options,step,state,(table,head)),enter(~join,~project,small,at,options,step,state,table,head,first))))

def Laws.codec_roof_native_scan_skip_suffix(join,project,tail,head,after,at,options,step,state,table,reads,padding):
  match tail after state:
    case Nil{} 0n _: {==}
    case Nil{} 1n++k Merge.Running{+remaining,target}:
      compare_same_read(~join,~project,[],head,1n+k,at,options,step,Merge.Running{remaining,target},table,reads,
        _ => Laws.codec_roof_native_empty_scan(~join,~project,k,U32.add(at,1),options,step,
          Merge.from_slot(~join,~project,head,options,step,Merge.Running{remaining,target}),table,padding))
    case Nil{} 1n+_ Merge.Full{_,_}: {==}
    case Nil{} 1n+_ Merge.FuelOut{_}: {==}
    case Con{_,_} _ Merge.Full{_,_}: {==}
    case Con{_,_} _ Merge.FuelOut{_}: {==}
    case Con{+next,+rest} _ Merge.Running{+remaining,target}:
      compare_same_read(~join,~project,Con{next,rest},head,after,at,options,step,Merge.Running{remaining,target},table,reads,
        more => Laws.codec_roof_native_scan_skip_suffix(~join,~project,rest,next,after,U32.add(at,1),options,step,
          Merge.from_slot(~join,~project,head,options,step,Merge.Running{remaining,target}),table,more,padding))

def max_left(+a: Nat, +b: Nat) -> {Nat.is_le(a,Nat.max(a,b)) == True{} : Bool}:
  match a b:
    case 0n _: A.zero_le(b)
    case 1n+k 0n: A.le_refl(k)
    case 1n+k 1n+j: max_left(k,j)

def max_right(+a: Nat, +b: Nat) -> {Nat.is_le(b,Nat.max(a,b)) == True{} : Bool}:
  match a b:
    case 0n _: A.le_refl(b)
    case 1n+k 0n: {==}
    case 1n+k 1n+j: max_right(k,j)

def max_within(+a: Nat, +b: Nat, +last: Nat,
  fits_a: {Nat.is_le(a,last) == True{} : Bool}, fits_b: {Nat.is_le(b,last) == True{} : Bool}) ->
  {Nat.is_le(Nat.max(a,b),last) == True{} : Bool}:
  match a b last:
    case 0n _ _: fits_b
    case 1n+k 0n _: fits_a
    case 1n+k 1n+j 0n:
      Empty.absurd({Nat.is_le(Nat.max(1n+k,1n+j),0n) == True{} : Bool},A.false_true(fits_a))
    case 1n+k 1n+j 1n+r: max_within(k,j,r,fits_a,fits_b)

def keep_previous(+address: Nat, +first: Nat, +last: Nat, +previous: Nat, covered: Laws.Contains(Merge.Covered{first,last},previous)) ->
  Laws.Contains(Merge.include_slot(address,Merge.Covered{first,last}),previous):
  (lower,upper) = covered
  (A.le_trans(Nat.min(address,first),first,previous,A.min_le_r(address,first),lower),
    A.le_trans(previous,last,Nat.max(address,last),upper,max_right(address,last)))

def widened(+address: Nat, +first: Nat, +last: Nat, +last_slot: Nat,
  new_ok: {Nat.is_le(address,last_slot) == True{} : Bool}, within: Laws.Within(Merge.Covered{first,last},last_slot)) ->
  Laws.Within(Merge.include_slot(address,Merge.Covered{first,last}),last_slot):
  (_,high) = within
  (A.le_trans(Nat.min(address,first),address,Nat.max(address,last),A.min_le_l(address,first),max_left(address,last)),
    max_within(address,last,last_slot,new_ok,high))

def Laws.codec_roof_span_write_bounds(address,span,last_slot,address_ok,within):
  match span:
    case Merge.NoneUsed{}:
      +same = A.le_refl(address)
      ((same,same),(same,address_ok),previous => old => Empty.absurd(Laws.Contains(Merge.Covered{address,address},previous),old))
    case Merge.Covered{+first,+last}:
      ((A.min_le_l(address,first),max_left(address,last)),widened(address,first,last,last_slot,address_ok,within),
        previous => covered => keep_previous(address,first,last,previous,covered))

def save_span(fits: Bool, at: U32, table: Array<Merge.Slot>, sizes: Merge.Sizes, span: Merge.Span, entry: Merge.Slot) ->
  {Laws.written(Merge.save(fits,at,table,sizes,span,entry)) == Laws.write_if(fits,span) : Maybe<&2,Merge.Span>}:
  match fits:
    case True{}: {==}
    case False{}: {==}

def Laws.codec_roof_span_place_exact(table,address,used,bins,limit,bin_limit,key,weights,span):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  save_span(Bool.and(Nat.is_lt(used,limit),Nat.is_le(total,bin_limit)),address,table,Merge.Size{1n+used,total},
    Merge.include_slot(U32.to_nat(address),span),Merge.Used{key,weights,size})

def Laws.codec_roof_span_replace_exact(table,address,used,bins,bin_limit,key,weights,span):
  +size = List.length(&2,Weights.Bin,weights)
  +total = Nat.add(bins,size)
  save_span(Nat.is_le(total,bin_limit),address,table,Merge.Size{used,total},span,Merge.Used{key,weights,size})

def add_zero_carry(+n: Nat, +word: Word(n), +carry: Bool) ->
  {Word.adc(n,word,Word.zero(n),False{},carry) == Bool.pick(Word(n),carry,Word.inc(n,word),word) : Word(n)}:
  match n:
    case 0n:
      match word carry:
        case WNil{} False{}: {==}
        case WNil{} True{}: {==}
    case 1n++k:
      match word carry:
        case WCon{False{},+tail} False{}:
          W.cons(k,False{},Word.adc(k,tail,Word.zero(k),False{},False{}),tail,add_zero_carry(k,tail,False{}))
        case WCon{True{},+tail} False{}:
          W.cons(k,True{},Word.adc(k,tail,Word.zero(k),False{},False{}),tail,add_zero_carry(k,tail,False{}))
        case WCon{False{},+tail} True{}:
          W.cons(k,True{},Word.adc(k,tail,Word.zero(k),False{},False{}),tail,add_zero_carry(k,tail,False{}))
        case WCon{True{},+tail} True{}:
          W.cons(k,False{},Word.adc(k,tail,Word.zero(k),False{},True{}),Word.inc(k,tail),add_zero_carry(k,tail,True{}))

def word_add_one(+n: Nat, +word: Word(1n+n)) ->
  {Word.add(1n+n,word,WCon{True{},Word.zero(n)}) == Word.inc(1n+n,word) : Word(1n+n)}:
  match word:
    case WCon{False{},+tail}:
      W.cons(n,True{},Word.adc(n,tail,Word.zero(n),False{},False{}),tail,add_zero_carry(n,tail,False{}))
    case WCon{True{},+tail}:
      W.cons(n,False{},Word.adc(n,tail,Word.zero(n),False{},True{}),Word.inc(n,tail),add_zero_carry(n,tail,True{}))

def add_one(+word: U32) -> {U32.add(word,1) == U32.inc(word) : U32}:
  match word:
    case U32{+bits}: W.u32(Word.add(32n,bits,WCon{True{},Word.zero(31n)}),Word.inc(32n,bits),word_add_one(31n,bits))

def advance_natural(+count: Nat, +base: Nat) ->
  {Laws.advance(count,U32.from_nat(base)) == U32.from_nat(Nat.add(count,base)) : U32}:
  match count:
    case 0n: {==}
    case 1n++k:
      +at = U32.from_nat(base)
      Equal.trans(U32,Laws.advance(k,U32.add(at,1)),Laws.advance(k,U32.from_nat(1n+base)),U32.from_nat(1n+Nat.add(k,base)),
        Equal.cong(U32,U32,i => Laws.advance(k,i),U32.add(at,1),U32.from_nat(1n+base),add_one(at)),
        Equal.trans(U32,Laws.advance(k,U32.from_nat(1n+base)),U32.from_nat(Nat.add(k,1n+base)),U32.from_nat(1n+Nat.add(k,base)),
          advance_natural(k,1n+base),
          Equal.cong(Nat,U32,U32.from_nat,Nat.add(k,1n+base),1n+Nat.add(k,base),A.add_succ(k,base))))

def advance_zero(+count: Nat) -> {Laws.advance(count,0) == U32.from_nat(count) : U32}:
  Equal.trans(U32,Laws.advance(count,0),U32.from_nat(Nat.add(count,0n)),U32.from_nat(count),
    advance_natural(count,0n),Equal.cong(Nat,U32,U32.from_nat,Nat.add(count,0n),count,A.add_zero(count)))

def full_fixed(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, length: Nat, at: U32,
  options: +List<Groups.Choice>, step: Merge.ScanStep, remaining: Nat, width: Merge.Sizes, -table: Array<Merge.Slot>) ->
  {Laws.scan(~join,~project,length,at,options,step,Merge.Full{remaining,width},table) == Merge.Full{remaining,width} : Merge.Metered}:
  match length:
    case 0n: {==}
    case 1n+k: {==}

def depleted_fixed(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, length: Nat, at: U32,
  options: +List<Groups.Choice>, step: Merge.ScanStep, width: Merge.Sizes, -table: Array<Merge.Slot>) ->
  {Laws.scan(~join,~project,length,at,options,step,Merge.FuelOut{width},table) == Merge.FuelOut{width} : Merge.Metered}:
  match length:
    case 0n: {==}
    case 1n+k: {==}

def both_fixed(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +n: Nat, +m: Nat, +from: U32, +to: U32,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -state: Merge.Metered, -table: Array<Merge.Slot>,
  wide: {Laws.scan(~join,~project,n,from,options,step,state,table) == state : Merge.Metered},
  narrow: {Laws.scan(~join,~project,m,to,options,step,state,table) == state : Merge.Metered}) ->
  {Laws.scan(~join,~project,n,from,options,step,state,table) == Laws.scan(~join,~project,m,to,options,step,state,table) : Merge.Metered}:
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,n,from,options,step,state,table),state,
    Laws.scan(~join,~project,m,to,options,step,state,table),wide,
    Equal.sym(Merge.Metered,Laws.scan(~join,~project,m,to,options,step,state,table),state,narrow))

def trim(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +before: Nat, +after: Nat, +head: Merge.Slot, +tail: +List<Merge.Slot>,
  +at: U32, +options: +List<Groups.Choice>, +step: Merge.ScanStep, state: Merge.Metered, -table: Array<Merge.Slot>,
  leading: Laws.OpenReads(table,at,before), interior: Laws.Reads(table,Laws.advance(before,at),Con{head,tail}),
  trailing: Laws.OpenReads(table,Laws.advance(1n+List.length(&2,Merge.Slot,tail),Laws.advance(before,at)),after)) ->
  {Laws.scan(~join,~project,Nat.add(before,Nat.add(List.length(&2,Merge.Slot,tail),after)),at,options,step,state,table) ==
    Laws.scan(~join,~project,List.length(&2,Merge.Slot,tail),Laws.advance(before,at),options,step,state,table) : Merge.Metered}:
  match before state:
    case 0n _: Laws.codec_roof_native_scan_skip_suffix(~join,~project,tail,head,after,at,options,step,state,table,interior,trailing)
    case 1n++k Merge.Running{+remaining,target}:
      +size = List.length(&2,Merge.Slot,tail)
      skip_head(~join,~project,k,Nat.add(size,after),at,options,step,remaining,target,table,
        Laws.scan(~join,~project,size,Laws.advance(1n+k,at),options,step,Merge.Running{remaining,target},table),leading,
        rest => trim(~join,~project,k,after,head,tail,U32.add(at,1),options,step,Merge.Running{remaining,target},table,rest,interior,trailing))
    case 1n++k Merge.Full{+remaining,+width}:
      +size = List.length(&2,Merge.Slot,tail)
      +total = Nat.add(1n+k,Nat.add(size,after))
      +first = Laws.advance(1n+k,at)
      both_fixed(~join,~project,total,size,at,first,options,step,Merge.Full{remaining,width},table,
        full_fixed(~join,~project,total,at,options,step,remaining,width,table),
        full_fixed(~join,~project,size,first,options,step,remaining,width,table))
    case 1n++k Merge.FuelOut{+width}:
      +size = List.length(&2,Merge.Slot,tail)
      +total = Nat.add(1n+k,Nat.add(size,after))
      +first = Laws.advance(1n+k,at)
      both_fixed(~join,~project,total,size,at,first,options,step,Merge.FuelOut{width},table,
        depleted_fixed(~join,~project,total,at,options,step,width,table),
        depleted_fixed(~join,~project,size,first,options,step,width,table))

def scanned_span(~join: Merge.CoefficientJoin(),~project: Upper.Cursor -> Merge.Key, +before: Nat, +size: Nat, +after: Nat,
  +options: +List<Groups.Choice>, +step: Merge.ScanStep, -table: Array<Merge.Slot>, -state: Merge.Metered,
  trimmed: {Laws.scan(~join,~project,Nat.add(before,Nat.add(size,after)),0,options,step,state,table) ==
    Laws.scan(~join,~project,size,Laws.advance(before,0),options,step,state,table) : Merge.Metered}) ->
  {Laws.scan(~join,~project,Nat.add(before,Nat.add(size,after)),0,options,step,state,table) ==
    Merge.scan_span(~join,~project,Merge.Covered{before,Nat.add(size,before)},options,step,table,state) : Merge.Metered}:
  +first = U32.from_nat(before)
  +right = Nat.sub(Nat.add(size,before),before)
  Equal.trans(Merge.Metered,Laws.scan(~join,~project,Nat.add(before,Nat.add(size,after)),0,options,step,state,table),
    Laws.scan(~join,~project,size,Laws.advance(before,0),options,step,state,table),
    Merge.scan_span(~join,~project,Merge.Covered{before,Nat.add(size,before)},options,step,table,state),trimmed,
    Equal.trans(Merge.Metered,Laws.scan(~join,~project,size,Laws.advance(before,0),options,step,state,table),
      Laws.scan(~join,~project,size,first,options,step,state,table),Laws.scan(~join,~project,right,first,options,step,state,table),
      Equal.cong(U32,Merge.Metered,at => Laws.scan(~join,~project,size,at,options,step,state,table),
        Laws.advance(before,0),first,advance_zero(before)),
      Equal.cong(Nat,Merge.Metered,left => Laws.scan(~join,~project,left,first,options,step,state,table),
        size,right,Equal.sym(Nat,right,size,A.subtract_added(size,before)))))

def Laws.codec_roof_span_scan_exact(join,project,before,after,head,tail,options,step,state,table,leading,interior,trailing):
  scanned_span(~join,~project,before,List.length(&2,Merge.Slot,tail),after,options,step,table,state,
    trim(~join,~project,before,after,head,tail,0,options,step,state,table,leading,interior,trailing))

def Laws.codec_roof_span_empty_exact(join,project,left,options,step,state,table,reads):
  Laws.codec_roof_native_empty_scan(~join,~project,left,0,options,step,state,table,reads)

def fresh_reads(+count: Nat, +depth: Nat, +start: U32) -> Laws.OpenReads(Array.new(Merge.Slot,depth,Merge.Open{}),start,count):
  match count:
    case 0n: Unit{}
    case 1n+k:
      (Hist.codec_histogram_uniform_read(Merge.Slot,depth,Merge.Open{},start),fresh_reads(k,depth,U32.add(start,1)))

def Laws.codec_roof_span_fresh_reads(layout,count,start):
  Merge.Layout{depth,_,_,_,_} = layout
  fresh_reads(count,depth,start)
