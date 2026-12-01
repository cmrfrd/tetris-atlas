import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecQuery.bend as Query
import ./Equality.bend as Eq
import ./CodecRoofUpper.bend as CursorProof
import ./CodecRoofUpperLaws.bend as Cursor
import ./ParityResidue.bend as Residue
import ./CodecRoofUpperOptionsLaws.bend as Laws

def no_below_zero(wanted: Nat,gate: Bool) ->
  {Bool.pick(Nat,Bool.and(Nat.is_lt(wanted,0n),gate),1n,0n) == 0n : Nat}:
  match wanted:
    case 0n: {==}
    case 1n+k: {==}

def below_split(wanted: Nat,edge: Nat,+want_gate: Bool,+edge_gate: Bool,
  equal_gate: {Nat.is_eq(wanted,edge) == True{} : Bool} -> {edge_gate == want_gate : Bool}) ->
  {Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(wanted,edge),edge_gate),1n,0n),Bool.pick(Nat,Bool.and(Nat.is_lt(wanted,edge),want_gate),1n,0n)) ==
    Bool.pick(Nat,Bool.and(Nat.is_lt(wanted,1n+edge),want_gate),1n,0n) : Nat}:
  match wanted edge:
    case 0n 0n:
      +amount = Bool.pick(Nat,edge_gate,1n,0n)
      Equal.trans(Nat,Nat.add(amount,0n),amount,Bool.pick(Nat,want_gate,1n,0n),A.add_zero(amount),
        Equal.cong(Bool,Nat,b => Bool.pick(Nat,b,1n,0n),edge_gate,want_gate,equal_gate({==})))
    case 0n 1n+k: {==}
    case 1n+k 0n:
      Equal.sym(Nat,Bool.pick(Nat,Bool.and(Nat.is_lt(k,0n),want_gate),1n,0n),0n,no_below_zero(k,want_gate))
    case 1n+k 1n+j: below_split(k,j,want_gate,edge_gate,equal_gate)

def nat_equal(a: Nat,b: Nat,yes: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+k: Empty.absurd({0n == 1n+k : Nat},A.false_true(yes))
    case 1n+k 0n: Empty.absurd({1n+k == 0n : Nat},A.false_true(yes))
    case 1n++k 1n++j: Equal.cong(Nat,Nat,n => 1n+n,k,j,nat_equal(k,j,yes))

def header_gate(+want: Nat,+edge: Nat,+yes: U32,+no: U32,hit: {Nat.is_eq(want,edge) == True{} : Bool}) ->
  {Upper.matches(U32.from_nat(16n+edge),yes,no) == Upper.matches(U32.from_nat(16n+want),yes,no) : Bool}:
  Equal.cong(Nat,Bool,n => Upper.matches(U32.from_nat(16n+n),yes,no),edge,want,Equal.sym(Nat,want,edge,nat_equal(want,edge,hit)))

def pack_exact(+edge: Nat,bound: {Nat.is_le(1n+edge,240n) == True{} : Bool}) ->
  {U32.to_nat(U32.from_nat(16n+edge)) == 16n+edge : Nat}:
  Bits.u32_from_nat_exact(16n+edge,A.le_trans(17n+edge,256n,Bits.word_range(32n),A.add_left(16n,1n+edge,240n,bound),{==}))

def both(allowed: Bool,hit: Bool) ->
  {Bool.pick(Nat,allowed,Bool.pick(Nat,hit,1n,0n),0n) == Bool.pick(Nat,Bool.and(hit,allowed),1n,0n) : Nat}:
  match allowed hit:
    case False{} False{}: {==}
    case False{} True{}: {==}
    case True{} False{}: {==}
    case True{} True{}: {==}

def kept(allowed: Bool,+bits: U32,+code: Nat,+tail: +List<Upper.Byte>) ->
  {Laws.copies(code,Upper.keep_byte(allowed,bits,tail)) ==
    Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(code,U32.to_nat(bits)),allowed),1n,0n),Laws.copies(code,tail)) : Nat}:
  match allowed:
    case False{}:
      +hit = Nat.is_eq(code,U32.to_nat(bits))
      +n = Laws.copies(code,tail)
      Equal.cong(Nat,Nat,v => Nat.add(v,n),0n,Bool.pick(Nat,Bool.and(hit,False{}),1n,0n),both(False{},hit))
    case True{}:
      +hit = Nat.is_eq(code,U32.to_nat(bits))
      +n = Laws.copies(code,tail)
      Equal.cong(Nat,Nat,v => Nat.add(v,n),Bool.pick(Nat,hit,1n,0n),Bool.pick(Nat,Bool.and(hit,True{}),1n,0n),both(True{},hit))

def admitted_header(+edge: Nat,+code: Nat,+yes: U32,+no: U32,bound: {Nat.is_le(1n+edge,240n) == True{} : Bool},
  +tail: +List<Upper.Byte>) ->
  {Laws.copies(code,Upper.keep_byte(Upper.matches(U32.from_nat(16n+edge),yes,no),U32.from_nat(16n+edge),tail)) ==
    Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(code,16n+edge),Upper.matches(U32.from_nat(16n+edge),yes,no)),1n,0n),Laws.copies(code,tail)) : Nat}:
  +bits = U32.from_nat(16n+edge)
  +allow = Upper.matches(bits,yes,no)
  +n = Laws.copies(code,tail)
  +a = Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(code,U32.to_nat(bits)),allow),1n,0n),n)
  +b = Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(code,16n+edge),allow),1n,0n),n)
  Equal.trans(Nat,Laws.copies(code,Upper.keep_byte(allow,bits,tail)),a,b,kept(allow,bits,code,tail),
    Equal.cong(Nat,Nat,u => Nat.add(Bool.pick(Nat,Bool.and(Nat.is_eq(code,u),allow),1n,0n),n),
      U32.to_nat(bits),16n+edge,pack_exact(edge,bound)))

def Laws.codec_roof_upper_option_copies(left,offset,yes,no,bound):
  match left:
    case 0n:
      +gate = Upper.matches(U32.from_nat(16n+offset),yes,no)
      Equal.sym(Nat,Laws.selected(0n,offset,yes,no),0n,no_below_zero(offset,gate))
    case 1n++k:
      +code : Nat = 16n+offset
      +bits = U32.from_nat(16n+k)
      +hit = Bool.pick(Nat,Bool.and(Nat.is_eq(offset,k),Upper.matches(bits,yes,no)),1n,0n)
      +rest = Upper.options(k,yes,no)
      +n = Laws.copies(code,rest)
      +old = Laws.selected(k,offset,yes,no)
      +new = Laws.selected(1n+k,offset,yes,no)
      +short = A.le_trans(k,1n+k,240n,A.le_step(k,k,A.le_refl(k)),bound)
      Equal.trans(Nat,Laws.copies(code,Upper.options(1n+k,yes,no)),Nat.add(hit,n),new,
        admitted_header(k,code,yes,no,bound,rest),
        Equal.trans(Nat,Nat.add(hit,n),Nat.add(hit,old),new,
          Equal.cong(Nat,Nat,v => Nat.add(hit,v),n,old,Laws.codec_roof_upper_option_copies(k,offset,yes,no,short)),
          below_split(offset,k,Upper.matches(U32.from_nat(code),yes,no),Upper.matches(bits,yes,no),
            eq => header_gate(offset,k,yes,no,eq))))

def below_prefix(minimum: Nat,code: Nat,extra: Nat,within: {Nat.is_lt(code,minimum) == True{} : Bool}) ->
  {Nat.is_eq(code,Nat.add(minimum,extra)) == False{} : Bool}:
  match minimum code:
    case 0n 0n: Empty.absurd({Nat.is_eq(0n,extra) == False{} : Bool},A.false_true(within))
    case 0n 1n+k: Empty.absurd({Nat.is_eq(1n+k,extra) == False{} : Bool},A.false_true(within))
    case 1n+k 0n: {==}
    case 1n+k 1n+n: below_prefix(k,n,extra,within)

def below_code(code: Nat,extra: Nat,within: {Nat.is_lt(code,16n) == True{} : Bool}) ->
  {Nat.is_eq(code,16n+extra) == False{} : Bool}:
  below_prefix(16n,code,extra,within)

def Laws.codec_roof_upper_option_below_range(left,code,yes,no,bound,below):
  match left:
    case 0n: {==}
    case 1n++k:
      +allow = Upper.matches(U32.from_nat(16n+k),yes,no)
      +hit = Nat.is_eq(code,16n+k)
      +head = Bool.pick(Nat,Bool.and(hit,allow),1n,0n)
      +rest = Upper.options(k,yes,no)
      +tail = Laws.copies(code,rest)
      +short = A.le_trans(k,1n+k,240n,A.le_step(k,k,A.le_refl(k)),bound)
      Equal.trans(Nat,Laws.copies(code,Upper.options(1n+k,yes,no)),Nat.add(head,tail),0n,
        admitted_header(k,code,yes,no,bound,rest),
        Query.sum_exact(head,tail,0n,0n,
          Equal.cong(Bool,Nat,v => Bool.pick(Nat,Bool.and(v,allow),1n,0n),hit,False{},below_code(code,k,below)),
          Laws.codec_roof_upper_option_below_range(k,code,yes,no,short,below)))

def population_checked(left: Nat) -> Bool:
  match left:
    case 0n: True{}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      Bool.and(Nat.is_eq(U32.popcount(bits),Cells.column_count(bits)),population_checked(k))

def accurate_if(keep: Bool,+bits: U32,+tail: +List<Upper.Byte>,
  +physically: {U32.popcount(bits) == Cells.column_count(bits) : Nat},rest: Laws.Accurate(tail)) ->
  Laws.Accurate(Upper.keep_byte(keep,bits,tail)):
  match keep:
    case False{}: rest
    case True{}:
      (physically,(Equal.cong(Nat,Nat,n => Nat.sub(Game.height(bits),n),U32.popcount(bits),Cells.column_count(bits),physically),rest))

def all_accurate(left: Nat,+yes: U32,+no: U32,+check: {population_checked(left) == True{} : Bool}) ->
  Laws.Accurate(Upper.options(left,yes,no)):
  match left:
    case 0n: Unit{}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      +here = Nat.is_eq(U32.popcount(bits),Cells.column_count(bits))
      +rest = population_checked(k)
      accurate_if(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),
        nat_equal(U32.popcount(bits),Cells.column_count(bits),Eq.and_left(here,rest,check)),
        all_accurate(k,yes,no,Eq.and_right(here,rest,check)))

def Laws.codec_roof_upper_options_physical_metrics(yes,no):
  all_accurate(240n,yes,no,{==})

def advance_label(+cursor: Upper.Cursor,+metrics: Laws.Metrics,+byte: Upper.Byte,
  known: Laws.Labeled(cursor,metrics),
  measured: Laws.Accurate(Con{byte,[]})) ->
  Laws.Labeled(Upper.join(cursor,byte),Laws.measure_byte(byte,metrics)):
  match cursor metrics byte:
    case Upper.Cursor{Upper.Tail{_,_,_},_,_,_,+spent,+residue} Laws.Metrics{+holes,+cells} Upper.Byte{+bits,+charge,+count}:
      (agree,odd) = known
      (population,(cost,_)) = measured
      +exact = Cells.column_count(bits)
      +combined = Nat.add(cells,exact)
      +middle = Nat.add(Nat.mod(cells,2n),exact)
      (Query.sum_exact(spent,charge,holes,Nat.sub(Game.height(bits),exact),agree,cost),
        Equal.trans(Nat,Nat.mod(Nat.add(residue,count),2n),Nat.mod(middle,2n),Nat.mod(combined,2n),
          Equal.cong(Nat,Nat,v => Nat.mod(v,2n),Nat.add(residue,count),middle,Query.sum_exact(residue,count,Nat.mod(cells,2n),exact,odd,population)),
          Residue.add(cells,exact)))

def continue_label(+head: Upper.Byte,+rest: +List<Upper.Byte>,+cursor: Upper.Cursor,+measured: Laws.Metrics,
  correct: Laws.Accurate(Con{head,rest}),labeled: Laws.Labeled(cursor,measured),
  resume: Laws.Accurate(rest) -> Laws.Labeled(Upper.join(cursor,head),Laws.measure_byte(head,measured)) ->
    Laws.Labeled(Cursor.append_word(rest,Upper.join(cursor,head)),Laws.measure(rest,Laws.measure_byte(head,measured)))) ->
  Laws.Labeled(Cursor.append_word(Con{head,rest},cursor),Laws.measure(Con{head,rest},measured)):
  match head:
    case Upper.Byte{+bits,+holes,+cells}:
      (+size,(+charge,tail)) = correct
      resume(tail,advance_label(cursor,measured,Upper.Byte{bits,holes,cells},labeled,(size,(charge,Unit{}))))

def labels(+word: +List<Upper.Byte>,+cursor: Upper.Cursor,+measured: Laws.Metrics,correct: Laws.Accurate(word),
  labeled: Laws.Labeled(cursor,measured)) ->
  Laws.Labeled(Cursor.append_word(word,cursor),Laws.measure(word,measured)):
  match word:
    case Nil{}: labeled
    case Con{+head,+rest}:
      continue_label(head,rest,cursor,measured,correct,labeled,tail => known =>
        labels(rest,Upper.join(cursor,head),Laws.measure_byte(head,measured),tail,known))

def Laws.codec_roof_upper_word_label(word,physical):
  labels(word,Upper.initial(),Laws.Metrics{0n,0n},physical,({==},{==}))
