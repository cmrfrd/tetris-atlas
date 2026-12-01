import Base
import ../Tetris/Cells.bend as Cells
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBandCount.bend as Band
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofMerge.bend as Merge
import ../Tetris/CodecFactors.bend as Factors
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofGrid.bend as Grid
import ./CodecRoofJointBudget.bend as BudgetProof
import ./CodecRoofJointBudgetLaws.bend as Budget
import ./CodecRoofNativePrefix.bend as NativePrefix
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial
import ./CodecRoofPhysicalRow.bend as RowProof
import ./CodecRoofPhysicalRowLaws.bend as Row
import ./CodecRoofPrefix.bend as Prefix
import ./CodecRoofProfile.bend as Profile
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofWeightedPolynomial.bend as NativeProof
import ./CodecRoofWeightedPolynomialLaws.bend as Native
import ./Rows.bend as Rows
import ./CodecRoofPrefixConsistencyLaws.bend as Laws

def marker_cell(n: Nat,+at: Nat,+row: Nat) ->
  {Cells.bit(n,Prefix.marker(n,at),row) == Bool.and(Nat.is_lt(row,n),Nat.is_eq(at,row)) : Bool}:
  match n at row:
    case 0n _ 0n: {==}
    case 0n _ 1n+k: {==}
    case 1n+k 0n 0n: {==}
    case 1n+k 1n+a 0n: {==}
    case 1n++k 0n 1n+r:
      Equal.trans(Bool,Cells.bit(k,Word.zero(k),r),False{},Bool.and(Nat.is_lt(r,k),False{}),
        Grid.zero_cell(k,r),Equal.sym(Bool,Bool.and(Nat.is_lt(r,k),False{}),False{},Prefix.and_false(Nat.is_lt(r,k))))
    case 1n+k 1n+a 1n+r: marker_cell(k,a,r)

def marker_read(+at: Nat,+row: Nat) ->
  {Cells.cell(U32.shln(1,at),row) == Bool.and(Nat.is_lt(row,32n),Nat.is_eq(at,row)) : Bool}:
  Equal.trans(Bool,Cells.cell(U32.shln(1,at),row),Cells.bit(32n,Prefix.marker(32n,at),row),Bool.and(Nat.is_lt(row,32n),Nat.is_eq(at,row)),
    Equal.cong(U32,Bool,v => Cells.cell(v,row),U32.shln(1,at),U32{Prefix.marker(32n,at)},Prefix.shift_marker(at)),marker_cell(32n,at,row))

def strictly_different(+at: Nat,+row: Nat,above: {Nat.is_le(1n+at,row) == True{} : Bool}) ->
  {Nat.is_eq(at,row) == False{} : Bool}:
  match at row:
    case 0n 0n: Empty.absurd({True{} == False{} : Bool},A.false_true(above))
    case 0n 1n+k: {==}
    case 1n+a 0n: {==}
    case 1n+a 1n+r: strictly_different(a,r,above)

def same_nat(a: Nat,b: Nat,hit: {Nat.is_eq(a,b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+r: Empty.absurd({0n == 1n+r : Nat},A.false_true(hit))
    case 1n+r 0n: Empty.absurd({1n+r == 0n : Nat},A.false_true(hit))
    case 1n++j 1n++k: Equal.cong(Nat,Nat,v => 1n+v,j,k,same_nat(j,k,hit))

def marker_missed(+at: Nat,+row: Nat,miss: {Nat.is_eq(at,row) == False{} : Bool}) ->
  {Cells.cell(U32.shln(1,at),row) == False{} : Bool}:
  +inside = Nat.is_lt(row,32n)
  Equal.trans(Bool,Cells.cell(U32.shln(1,at),row),Bool.and(inside,Nat.is_eq(at,row)),False{},marker_read(at,row),
    Equal.trans(Bool,Bool.and(inside,Nat.is_eq(at,row)),Bool.and(inside,False{}),False{},
      Equal.cong(Bool,Bool,b => Bool.and(inside,b),Nat.is_eq(at,row),False{},miss),Prefix.and_false(inside)))

def clear(+row: Nat,mask: Count.Fixed) -> Type:
  Count.Fixed{ones,zeros} = mask
  {Cells.cell(ones,row) == False{} : Bool} & {Cells.cell(zeros,row) == False{} : Bool}

def or_false_right(value: Bool) -> {Bool.or(value,False{}) == value : Bool}:
  match value:
    case False{}: {==}
    case True{}: {==}

def unchanged_bit(n: Nat,+a: Word(n),+b: Word(n),+row: Nat,absent: {Cells.bit(n,b,row) == False{} : Bool}) ->
  {Cells.bit(n,Word.or(n,a,b),row) == Cells.bit(n,a,row) : Bool}:
  match n a b row:
    case 0n WNil{} WNil{} _: {==}
    case 1n+k WCon{+left,_} WCon{+right,_} 0n:
      %Equal.sym(Bool,right,False{},absent) : {Bool.or(left,_) == left : Bool}
      or_false_right(left)
    case 1n+k WCon{_,tail} WCon{_,rest} 1n+r: unchanged_bit(k,tail,rest,r,absent)

def keep_or(+a: U32,+b: U32,+row: Nat,absent: {Cells.cell(b,row) == False{} : Bool}) ->
  {Cells.cell(U32.or(a,b),row) == Cells.cell(a,row) : Bool}:
  match a b:
    case U32{left} U32{right}: unchanged_bit(32n,left,right,row,absent)

def clear_or(+a: U32,+b: U32,+row: Nat,zero_a: {Cells.cell(a,row) == False{} : Bool},zero_b: {Cells.cell(b,row) == False{} : Bool}) ->
  {Cells.cell(U32.or(a,b),row) == False{} : Bool}:
  Equal.trans(Bool,Cells.cell(U32.or(a,b),row),Cells.cell(a,row),False{},keep_or(a,b,row,zero_b),zero_a)

def outside_step(+row: Nat,+bit: U32,filled: Bool,+prior: Upper.Masked,
  absent: {Cells.cell(bit,row) == False{} : Bool},empty: clear(row,Laws.fixed(prior))) ->
  clear(row,Laws.fixed(Upper.set_bit(filled,bit,prior))):
  match filled prior:
    case True{} Upper.Masked{Count.Fixed{ones,_},_}:
      (zero_one,zero_zero) = empty
      (clear_or(ones,bit,row,zero_one,absent),zero_zero)
    case False{} Upper.Masked{Count.Fixed{_,zeros},_}:
      (zero_one,zero_zero) = empty
      (zero_one,clear_or(zeros,bit,row,zero_zero,absent))

def outside(rows: Nat,+prefix: +List<Bool>,+row: Nat,+above: {Nat.is_le(rows,row) == True{} : Bool}) ->
  clear(row,Laws.fixed(Upper.take(rows,prefix))):
  match rows prefix:
    case 0n _: (Grid.zero_cell(32n,row),Grid.zero_cell(32n,row))
    case 1n+k Nil{}: (Grid.zero_cell(32n,row),Grid.zero_cell(32n,row))
    case 1n++k Con{head,+tail}:
      outside_step(row,U32.shln(1,k),head,Upper.take(k,tail),marker_missed(k,row,strictly_different(k,row,above)),
        outside(k,tail,row,A.le_trans(k,1n+k,row,A.le_step(k,k,A.le_refl(k)),above)))

def overlap(+row: Nat,mask: Count.Fixed) -> Bool:
  Count.Fixed{ones,zeros} = mask
  Bool.and(Cells.cell(ones,row),Cells.cell(zeros,row))

def keep_apart(+row: Nat,+bit: U32,filled: Bool,+prior: Upper.Masked,
  absent: {Cells.cell(bit,row) == False{} : Bool},safe: {overlap(row,Laws.fixed(prior)) == False{} : Bool}) ->
  {overlap(row,Laws.fixed(Upper.set_bit(filled,bit,prior))) == False{} : Bool}:
  match filled prior:
    case True{} Upper.Masked{Count.Fixed{+ones,+zeros},_}:
      %Equal.sym(Bool,Cells.cell(U32.or(ones,bit),row),Cells.cell(ones,row),keep_or(ones,bit,row,absent)) : {Bool.and(_,Cells.cell(zeros,row)) == False{} : Bool}
      safe
    case False{} Upper.Masked{Count.Fixed{+ones,+zeros},_}:
      %Equal.sym(Bool,Cells.cell(U32.or(zeros,bit),row),Cells.cell(zeros,row),keep_or(zeros,bit,row,absent)) : {Bool.and(Cells.cell(ones,row),_) == False{} : Bool}
      safe

def newly_apart(+row: Nat,+bit: U32,filled: Bool,+prior: Upper.Masked,empty: clear(row,Laws.fixed(prior))) ->
  {overlap(row,Laws.fixed(Upper.set_bit(filled,bit,prior))) == False{} : Bool}:
  match filled prior:
    case True{} Upper.Masked{Count.Fixed{+ones,+zeros},_}:
      (_,zero) = empty
      %Equal.sym(Bool,Cells.cell(zeros,row),False{},zero) : {Bool.and(Cells.cell(U32.or(ones,bit),row),_) == False{} : Bool}
      Prefix.and_false(Cells.cell(U32.or(ones,bit),row))
    case False{} Upper.Masked{Count.Fixed{+ones,+zeros},_}:
      (one,_) = empty
      %Equal.sym(Bool,Cells.cell(ones,row),False{},one) : {Bool.and(_,Cells.cell(U32.or(zeros,bit),row)) == False{} : Bool}
      {==}

def choose_apart(hit: Bool,+row: Nat,+bit: U32,+filled: Bool,+prior: Upper.Masked,
  missed: {hit == False{} : Bool} -> {Cells.cell(bit,row) == False{} : Bool},
  blank: {hit == True{} : Bool} -> clear(row,Laws.fixed(prior)),
  old: Unit -> {overlap(row,Laws.fixed(prior)) == False{} : Bool}) ->
  {overlap(row,Laws.fixed(Upper.set_bit(filled,bit,prior))) == False{} : Bool}:
  match hit:
    case True{}: newly_apart(row,bit,filled,prior,blank({==}))
    case False{}: keep_apart(row,bit,filled,prior,missed({==}),old(Unit{}))

def apart(rows: Nat,+prefix: +List<Bool>,+row: Nat) ->
  {overlap(row,Laws.fixed(Upper.take(rows,prefix))) == False{} : Bool}:
  match rows prefix:
    case 0n _:
      %Equal.sym(Bool,Cells.cell(0,row),False{},Grid.zero_cell(32n,row)) : {Bool.and(_,Cells.cell(0,row)) == False{} : Bool}
      {==}
    case 1n+k Nil{}:
      %Equal.sym(Bool,Cells.cell(0,row),False{},Grid.zero_cell(32n,row)) : {Bool.and(_,Cells.cell(0,row)) == False{} : Bool}
      {==}
    case 1n++k Con{+head,+tail}:
      +prior = Upper.take(k,tail)
      choose_apart(Nat.is_eq(k,row),row,U32.shln(1,k),head,prior,miss => marker_missed(k,row,miss),
        hit => outside(k,tail,row,A.le_right(k,k,row,same_nat(k,row,hit),A.le_refl(k))),
        _ => apart(k,tail,row))

def separate(+mask: Count.Fixed,all: @+row: Nat -> {overlap(row,mask) == False{} : Bool}) -> Laws.disjoint(mask):
  match mask:
    case Count.Fixed{+ones,+zeros}:
      +both = U32.and(ones,zeros)
      Profile.equal_u32(both,0,+row =>
        Equal.trans(Bool,Cells.cell(both,row),Bool.and(Cells.cell(ones,row),Cells.cell(zeros,row)),Cells.cell(0,row),
          Rows.cell_and(ones,zeros,row),Equal.trans(Bool,Bool.and(Cells.cell(ones,row),Cells.cell(zeros,row)),False{},Cells.cell(0,row),
            all(row),Equal.sym(Bool,Cells.cell(0,row),False{},Grid.zero_cell(32n,row)))))

def Laws.codec_roof_prefix_column_disjoint(rows,prefix):
  separate(Laws.fixed(Upper.take(rows,prefix)),+row => apart(rows,prefix,row))

def Disjoint(masks: +List<Count.Fixed>) -> Data:
  match masks:
    case Nil{}: Unit
    case Con{mask,rest}: Sigma<&2,&2,Laws.disjoint(mask),_ => Disjoint(rest)>

def append(+masked: Upper.Masked,+width: Nat,first: Laws.disjoint(Laws.fixed(masked)),
  more: @+rest: +List<Bool> -> Disjoint(Upper.masks(width,rest))) ->
  Disjoint(Upper.append_mask(masked,rest => Upper.masks(width,rest))):
  match masked:
    case Upper.Masked{_,rest}: (first,more(rest))

def prefix_disjoint(width: Nat,+prefix: +List<Bool>) -> Disjoint(Upper.masks(width,prefix)):
  match width:
    case 0n: Unit{}
    case 1n++k: append(Upper.take(20n,prefix),k,Laws.codec_roof_prefix_column_disjoint(20n,prefix),rest => prefix_disjoint(k,rest))

def cache_ok(+window: U32,masks: +List<Count.Fixed>,okay: Disjoint(masks)) ->
  {Band.consistent(window,masks) == True{} : Bool}:
  match masks:
    case Nil{}: {==}
    case Con{Count.Fixed{+ones,+zeros},+rest}:
      (first,more) = okay
      %Equal.sym(U32,U32.and(ones,zeros),0,first) :
        {Bool.and(U32.is_zero(U32.and(window,_)),Band.consistent(window,rest)) == True{} : Bool}
      %Equal.sym(U32,U32.and(window,0),0,Prefix.cleared(window)) :
        {Bool.and(U32.is_zero(_),Band.consistent(window,rest)) == True{} : Bool}
      cache_ok(window,rest,more)

def Laws.codec_roof_prefix_cache_mask_consistent(width,prefix,window):
  cache_ok(window,Upper.masks(width,prefix),prefix_disjoint(width,prefix))

def row_head(yes: Bool,no: Bool,+rest: +List<Row.Cell>,separated: {Bool.and(yes,no) == False{} : Bool},
  good: Row.consistent(rest)) -> Row.consistent(Con{Row.mask(yes,no),rest}):
  match yes no:
    case False{} False{}: good
    case False{} True{}: good
    case True{} False{}: good
    case True{} True{}: A.false_true(Equal.sym(Bool,True{},False{},separated))

def valid_row(+row: Nat,+masks: +List<Count.Fixed>,+within: {Nat.is_lt(row,32n) == True{} : Bool},okay: Disjoint(masks)) ->
  Row.consistent(Row.constraints(row,masks)):
  match masks:
    case Nil{}: Unit{}
    case Con{Count.Fixed{+ones,+zeros},+rest}:
      (first,more) = okay
      +yes = Cells.cell(ones,row)
      +no = Cells.cell(zeros,row)
      +needs = U32.is_ne(U32.and(ones,U32.shln(1,row)),0)
      +bans = U32.is_ne(U32.and(zeros,U32.shln(1,row)),0)
      +tail = Row.constraints(row,rest)
      +both = U32.and(ones,zeros)
      +over = Equal.trans(Bool,Bool.and(yes,no),Cells.cell(both,row),False{},
        Equal.sym(Bool,Cells.cell(both,row),Bool.and(yes,no),Rows.cell_and(ones,zeros,row)),
        Equal.trans(Bool,Cells.cell(both,row),Cells.cell(0,row),False{},
          Equal.cong(U32,Bool,bits => Cells.cell(bits,row),both,0,first),Grid.zero_cell(32n,row)))
      %Equal.sym(Bool,needs,yes,Prefix.present(ones,row,within)) : Row.consistent(Con{Row.mask(_,bans),tail})
      %Equal.sym(Bool,bans,no,Prefix.present(zeros,row,within)) : Row.consistent(Con{Row.mask(yes,_),tail})
      row_head(yes,no,tail,over,valid_row(row,rest,within,more))

def valid_rows(rows: Nat,+masks: +List<Count.Fixed>,+within: {Nat.is_le(rows,32n) == True{} : Bool},+okay: Disjoint(masks)) ->
  Row.ValidRows(rows,masks):
  match rows:
    case 0n: Unit{}
    case 1n++k:
      (valid_row(k,masks,A.le_lt(k,31n,within),okay),valid_rows(k,masks,A.le_step(k,31n,within),okay))

def Laws.codec_roof_prefix_valid_physical_rows(width,prefix,rows,within):
  valid_rows(rows,Upper.masks(width,prefix),within,prefix_disjoint(width,prefix))

def prepared_cache(+prefix: +List<Bool>,+cap: Nat) ->
  {Band.build(Laws.key(cap),12n,Upper.masks(10n,prefix)) ==
    Some{Native.prepared(12n,10n,cap,Upper.masks(10n,prefix))} : Maybe<&1,Band.Cache>}:
  +fixed = Upper.masks(10n,prefix)
  +window = Factors.window(12n)
  +len = List.length(&2,Count.Fixed,fixed)
  +consistent = Band.consistent(window,fixed)
  +ready = Equal.trans(Bool,Bool.and(Nat.is_eq(len,10n),consistent),consistent,True{},
    Equal.cong(Nat,Bool,n => Bool.and(Nat.is_eq(n,10n),consistent),len,10n,Width.masks_length(10n,prefix)),
    Laws.codec_roof_prefix_cache_mask_consistent(10n,prefix,window))
  Native.codec_roof_band_build_population_cache(10n,20n,20n,cap,12n,fixed,ready)

def Laws.codec_roof_supported_prefix_uses_prepared_cache(prefix,depth,bins_per_slot,cap,fuel):
  +fixed = Upper.masks(10n,prefix)
  +limit = Laws.allowance(depth,bins_per_slot)
  +plan = Merge.layout_limited(depth,limit)
  native_cache = Band.build(Laws.key(cap),12n,fixed)
  ready : Maybe<&1,Band.Cache> = Some{Native.prepared(12n,10n,cap,fixed)}
  Equal.cong(Maybe<&1,Band.Cache>,Merge.Report,cache => Merge.query(~Merge.key,cache,Upper.columns(fixed),plan,cap,fuel),
    native_cache,ready,prepared_cache(prefix,cap))

def carry_receipt(~mass: Digits.Number -> Nat,+model: Polynomial.Polynomial,+area: Nat,+cap: Nat,+modulus: Nat,+fuel: Nat,
  +spectrum: Merge.Spectrum,+actual: Merge.Report,+joined: Merge.Report,
  same: {actual == joined : Merge.Report},proof: Budget.Receipt(~mass,model,area,cap,modulus,fuel,spectrum,joined)) ->
  Budget.Receipt(~mass,model,area,cap,modulus,fuel,spectrum,actual):
  %Equal.sym(Merge.Report,actual,joined,same) : Budget.Receipt(~mass,model,area,cap,modulus,fuel,spectrum,_)
  proof

def Laws.codec_roof_prefix_merge_assembly_receipt(mass,add,scale,deposit,combine,prefix,depth,bins_per_slot,cap,fuel,allowed,zero,one):
  +fixed = Upper.masks(10n,prefix)
  +key = Laws.key(cap)
  +spectrum = NativePrefix.spectrum(prefix,depth,Laws.allowance(depth,bins_per_slot),cap,fuel)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +actual = Merge.count_limited(key,prefix,depth,bins_per_slot,fuel)
  +active = Merge.supported(key,prefix,depth,bins_per_slot,fuel,True{})
  +joined = Merge.join_count(spectrum,Native.prepared(12n,10n,cap,fixed),fuel)
  +same = Equal.trans(Merge.Report,actual,active,joined,
    Equal.cong(Bool,Merge.Report,ready => Merge.supported(key,prefix,depth,bins_per_slot,fuel,ready),
      Laws.admissible(prefix,depth,bins_per_slot),True{},allowed),
    Laws.codec_roof_supported_prefix_uses_prepared_cache(prefix,depth,bins_per_slot,cap,fuel))
  carry_receipt(~mass,model,Native.area(12n,10n),cap,Native.modulus(10n),fuel,spectrum,actual,joined,same,
    Budget.codec_roof_join_assembly_budget_receipt(~mass,~add,~scale,~deposit,~combine,12n,10n,cap,fixed,spectrum,fuel,
      {==},{==},{==},Laws.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),zero,one))
