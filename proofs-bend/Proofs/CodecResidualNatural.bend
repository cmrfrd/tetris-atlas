import Base
import ../Tetris/CodecCatalog.bend as Catalog
import ../Tetris/CodecResidual.bend as Residual
import ../Tetris/CodecRowSweep.bend as Sweep
import ../Tetris/Solid.bend as Solid
import ./Arithmetic.bend as A
import ./Bits.bend as Bits
import ./CodecArrayAddress.bend as Address
import ./CodecPacked.bend as Packed
import ./CodecPrefixCharge.bend as Charge
import ./CodecPrefixChargeLaws.bend as Prefix
import ./CodecResidualBudgetLaws.bend as Budget
import ./CodecResidualColumnsLaws.bend as Columns
import ./CodecResidualResidue.bend as ResidueProof
import ./CodecResidualResidueLaws.bend as Observe
import ./CodecWide.bend as Div
import ./Equality.bend as E
import ./PotentialCount.bend as Sum
import ./CodecResidualNaturalLaws.bend as Laws

def debit_bound(+n: Nat,+word: Word(n)) ->
  {Nat.is_le(Prefix.prefix_debit(n,False{},word),n) == True{} : Bool}:
  +debit = Prefix.prefix_debit(n,False{},word)
  +limit = Sweep.column_pending_empty(n)
  A.le_trans(debit,limit,n,Prefix.codec_column_pending_holes_bounded(n,False{},word),Charge.empty_pending_within_open(n))

def cut_bound(+height: Nat,+left: Nat,cut: Columns.Cut<height>,
  tail_bound: @+bits: +List<Bool> -> {Nat.is_le(Budget.prefix_holes(left,height,bits),Nat.mul(left,height)) == True{} : Bool}) ->
  {Nat.is_le(Budget.sliced_holes(height,cut,tail => Budget.prefix_holes(left,height,tail)),
    Nat.add(height,Nat.mul(left,height))) == True{} : Bool}:
  match cut:
    case Columns.Complete{+word,+tail}:
      Sum.add_both(Prefix.prefix_debit(height,False{},word),height,Budget.prefix_holes(left,height,tail),
        Nat.mul(left,height),debit_bound(height,word),tail_bound(tail))
    case Columns.Partial{+read,+open,+word,span}:
      +present = Prefix.prefix_debit(read,False{},word)
      +end = Nat.add(read,1n+open)
      +rest = Nat.mul(left,height)
      +room = Nat.add(height,rest)
      A.le_trans(present,read,room,debit_bound(read,word),
        A.le_trans(read,height,room,
          A.le_right(read,end,height,span,Div.le_append(read,1n+open)),Div.le_append(height,rest)))

def total_debit_bound(+columns: Nat,+height: Nat,+bits: +List<Bool>) ->
  {Nat.is_le(Budget.prefix_holes(columns,height,bits),Nat.mul(columns,height)) == True{} : Bool}:
  match columns:
    case 0n: {==}
    case 1n+k:
      cut_bound(height,k,Columns.take(height,bits),+tail => total_debit_bound(k,height,tail))

def capped_flag(+spent: Nat,+cap: Nat,+area: Nat,within: {Nat.is_le(spent,area) == True{} : Bool}) ->
  {Nat.is_le(spent,Nat.min(cap,area)) == Nat.is_le(spent,cap) : Bool}:
  match spent cap area:
    case 0n _ _:
      Equal.trans(Bool,Nat.is_le(0n,Nat.min(cap,area)),True{},Nat.is_le(0n,cap),A.zero_le(Nat.min(cap,area)),
        Equal.sym(Bool,Nat.is_le(0n,cap),True{},A.zero_le(cap)))
    case 1n+s 0n _: {==}
    case 1n+s 1n+c 0n:
      Empty.absurd({Nat.is_le(1n+s,Nat.min(1n+c,0n)) == Nat.is_le(1n+s,1n+c) : Bool},A.false_true(within))
    case 1n+s 1n+c 1n+a: capped_flag(s,c,a,within)

def area_bound(+columns: Nat,+rows: Nat,wide: {Nat.is_le(columns,14n) == True{} : Bool},
  high: {Nat.is_le(rows,28n) == True{} : Bool}) -> {Nat.is_le(Nat.mul(columns,rows),392n) == True{} : Bool}:
  A.le_trans(Nat.mul(columns,rows),Nat.mul(14n,rows),392n,
    Packed.mul_right(columns,14n,rows,wide),Div.mul_fixed(14n,rows,28n,high))

def cap_conversion(+cap: Nat,+area: Nat,small: {Nat.is_le(area,392n) == True{} : Bool}) ->
  {U32.to_nat(U32.from_nat(Nat.min(cap,area))) == Nat.min(cap,area) : Nat}:
  +clipped = Nat.min(cap,area)
  +tiny = A.le_trans(clipped,area,392n,A.min_le_r(cap,area),small)
  +fits_nine = A.le_trans(1n+clipped,393n,Bits.word_range(9n),tiny,{==})
  Bits.u32_from_nat_exact(clipped,A.le_trans(1n+clipped,Bits.word_range(9n),Bits.word_range(32n),
    fits_nine,Address.range_monotone(9n,32n,{==})))

def residue_is_zero(+n: Nat,canonical: {Nat.is_le(n,3n) == True{} : Bool}) ->
  {U32.is_zero(U32.from_nat(n)) == Nat.is_eq(n,0n) : Bool}:
  match n:
    case 0n: {==}
    case 1n: {==}
    case 2n: {==}
    case 3n: {==}
    case 4n+k:
      Empty.absurd({U32.is_zero(U32.from_nat(4n+k)) == Nat.is_eq(4n+k,0n) : Bool},A.false_true(canonical))

def bounded_quota(radix: Observe.Radix) -> {Nat.is_le(Observe.quota(radix),3n) == True{} : Bool}:
  match radix:
    case Observe.Mod1{}: {==}
    case Observe.Mod2{}: {==}
    case Observe.Mod4{}: {==}

def small_residue(+population: Nat,+remainder: Nat) ->
  {U32.is_zero(U32.from_nat(Nat.mod(population,Catalog.cell_modulus(remainder)))) ==
    Nat.is_eq(Nat.mod(population,Catalog.cell_modulus(remainder)),0n) : Bool}:
  +radix = Observe.select(remainder)
  +quota = Observe.quota(radix)
  +value = Nat.mod(population,1n+quota)
  %ResidueProof.catalog_modulus(remainder) :
    {U32.is_zero(U32.from_nat(Nat.mod(population,_))) == Nat.is_eq(Nat.mod(population,_),0n) : Bool}
  residue_is_zero(value,A.le_trans(value,quota,3n,Div.division_remainder_fits(quota,population),bounded_quota(radix)))

def reject(common_clear: Bool,packed: Bool) ->
  {False{} == Bool.and(common_clear,Bool.and(packed,False{})) : Bool}:
  match common_clear packed:
    case _ False{}: {==}
    case True{} True{}: {==}
    case False{} True{}: {==}

def admitted(common_clear: Bool,packed: Bool,residue_ok: Bool) ->
  {Bool.and(common_clear,Bool.and(packed,residue_ok)) ==
    Bool.and(common_clear,Bool.and(packed,Bool.and(True{},residue_ok))) : Bool}:
  match residue_ok:
    case False{}: {==}
    case True{}: {==}

def gates(allowed: Bool,+mask: Prefix.PackedColumns,+spent: Nat,+cap: Nat,+residue: U32) ->
  {Observe.observed_accepts(mask,Prefix.pay_if(allowed,spent,cap),residue) ==
    Laws.allows(mask,allowed,U32.is_zero(residue)) : Bool}:
  match allowed mask:
    case False{} Prefix.PackedColumns{+common,+occupied,_}:
      reject(U32.is_zero(common),Solid.column_prefix(occupied))
    case True{} Prefix.PackedColumns{+common,+occupied,_}:
      admitted(U32.is_zero(common),Solid.column_prefix(occupied),U32.is_zero(residue))

def natural_gates(+columns: Nat,+playable: Nat,+rows: Nat,+cap: Nat,+prefix: +List<Bool>,
  wide: {Nat.is_le(columns,14n) == True{} : Bool},high: {Nat.is_le(rows,28n) == True{} : Bool}) ->
  {Observe.observed_key(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},prefix) ==
    Laws.natural(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,cap},prefix) : Bool}:
  +area = Nat.mul(columns,rows)
  +clipped = Nat.min(cap,area)
  +spent = Budget.prefix_holes(columns,rows,prefix)
  +mask = Columns.observe(columns,rows,prefix,Columns.seed(rows),0)
  +count = Observe.cells(area,prefix)
  +remainder = Nat.mod(columns,4n)
  +modulus = Catalog.cell_modulus(remainder)
  +residue = U32.from_nat(Nat.mod(count,modulus))
  +flag = Nat.is_le(spent,clipped)
  +allowed = Nat.is_le(spent,cap)
  +res_ok = Nat.is_eq(Nat.mod(count,modulus),0n)
  +target = Laws.allows(mask,allowed,res_ok)
  %Equal.sym(Nat,U32.to_nat(U32.from_nat(clipped)),clipped,cap_conversion(cap,area,area_bound(columns,rows,wide,high))) :
    {Observe.observed_accepts(mask,Prefix.pay(spent,_),residue) == target : Bool}
  Equal.trans(Bool,Observe.observed_accepts(mask,Prefix.pay(spent,clipped),residue),
    Laws.allows(mask,flag,U32.is_zero(residue)),target,gates(flag,mask,spent,clipped,residue),
    Equal.trans(Bool,Laws.allows(mask,flag,U32.is_zero(residue)),Laws.allows(mask,allowed,U32.is_zero(residue)),target,
      Equal.cong(Bool,Bool,ok => Laws.allows(mask,ok,U32.is_zero(residue)),flag,allowed,
        capped_flag(spent,cap,area,total_debit_bound(columns,rows,prefix))),
      Equal.cong(Bool,Bool,ok => Laws.allows(mask,allowed,ok),U32.is_zero(residue),res_ok,small_residue(count,remainder))))

def row_bound(+columns: Nat,+playable: Nat,+rows: Nat,+holes: Nat,
  valid: {Catalog.valid(Catalog.CodecKey{Catalog.Dimensions{columns,playable},rows,holes}) == True{} : Bool}) ->
  {Nat.is_le(rows,28n) == True{} : Bool}:
  +row_limits = Bool.and(Nat.is_le(rows,playable),Nat.is_le(playable,28n))
  +rows_valid = Bool.and(Nat.is_le(2n,rows),row_limits)
  +all = Bool.and(Nat.is_le(columns,14n),rows_valid)
  +limits = E.and_right(Nat.is_le(2n,rows),row_limits,
    E.and_right(Nat.is_le(columns,14n),rows_valid,E.and_right(Nat.is_le(1n,columns),all,valid)))
  A.le_trans(rows,playable,28n,E.and_left(Nat.is_le(rows,playable),Nat.is_le(playable,28n),limits),
    E.and_right(Nat.is_le(rows,playable),Nat.is_le(playable,28n),limits))

def Laws.codec_residual_catalog_natural_acceptance(key,prefix,valid):
  match key:
    case Catalog.CodecKey{Catalog.Dimensions{+columns,+playable},0n,+cap}:
      Empty.absurd({Residual.accepts(Observe.reached(key,prefix)) == Laws.natural(key,prefix) : Bool},
        A.false_true(E.and_right(Nat.is_le(columns,14n),False{},
          E.and_right(Nat.is_le(1n,columns),Bool.and(Nat.is_le(columns,14n),False{}),valid))))
    case Catalog.CodecKey{Catalog.Dimensions{+columns,+playable},1n+k,+cap}:
      +valid_rows = row_bound(columns,playable,1n+k,cap,valid)
      Equal.trans(Bool,Residual.accepts(Observe.reached(key,prefix)),Observe.observed_key(key,prefix),Laws.natural(key,prefix),
        Observe.codec_residual_catalog_observed_acceptance(columns,k,playable,cap,prefix,A.le_trans(1n+k,28n,32n,valid_rows,{==})),
        natural_gates(columns,playable,1n+k,cap,prefix,Charge.catalog_columns_fit(columns,playable,1n+k,cap,valid),valid_rows))
