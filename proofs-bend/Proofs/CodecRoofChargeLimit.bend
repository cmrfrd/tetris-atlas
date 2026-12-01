import Base
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofGroups.bend as Groups
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecRoofChargeFold.bend as FoldProof
import ./CodecRoofChargeFoldLaws.bend as Fold
import ./CodecRoofChargeLimitLaws.bend as Laws
import ./CodecRoofGroups.bend as GroupProof
import ./CodecRoofGroupsLaws.bend as Group

def sum_first(+first: Nat,+later: Nat,+limit: Nat,fit: {Nat.is_le(Nat.add(first,later),limit) == True{} : Bool}) ->
  {Nat.is_le(first,limit) == True{} : Bool}:
  +sum = Nat.add(first,later)
  A.le_trans(first,sum,limit,A.le_left(Nat.add(first,0n),first,sum,A.add_zero(first),A.add_left(first,0n,later,A.zero_le(later))),fit)

def sum_later(+first: Nat,+later: Nat,+limit: Nat,fit: {Nat.is_le(Nat.add(first,later),limit) == True{} : Bool}) ->
  {Nat.is_le(later,limit) == True{} : Bool}:
  +sum = Nat.add(first,later)
  A.le_trans(later,sum,limit,A.add_right(0n,first,later,A.zero_le(first)),fit)

def multiply_one(value: Nat) -> {Nat.mul(value,1n) == value : Nat}:
  match value:
    case 0n: {==}
    case 1n++k: Equal.cong(Nat,Nat,n => 1n+n,Nat.mul(k,1n),k,multiply_one(k))

def count_total(values: +List<Groups.Counted>) -> Nat:
  Fold.charge_sum(~Unit,~Fold.one,Unit{},values)

def charges_fit(+limit: Nat,values: +List<Groups.Counted>,
  +fit: {Nat.is_le(count_total(values),limit) == True{} : Bool}) ->
  Laws.ChargesFit(limit,values):
  match values:
    case Nil{}: Unit{}
    case Con{Groups.Counted{_,+ways},+rest}:
      +weighted = Nat.mul(ways,1n)
      +tail = count_total(rest)
      (A.le_left(weighted,ways,limit,multiply_one(ways),sum_first(weighted,tail,limit,fit)),
        charges_fit(limit,rest,sum_later(weighted,tail,limit,fit)))

def one_byte(+_context: Unit,+_column: U32,+_byte: Upper.Byte) -> Nat:
  1n

def byte_total(+column: U32,values: +List<Upper.Byte>) ->
  {Group.byte_sum(~Unit,~one_byte,Unit{},column,values) == List.length(&2,Upper.Byte,values) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Group.byte_sum(~Unit,~one_byte,Unit{},column,rest),List.length(&2,Upper.Byte,rest),byte_total(column,rest))

def original_total(~key: Upper.Byte -> U32,values: +List<Upper.Byte>) ->
  {Group.original(~Unit,~key,~one_byte,Unit{},values) == List.length(&2,Upper.Byte,values) : Nat}:
  match values:
    case Nil{}: {==}
    case Con{_,+rest}:
      Equal.cong(Nat,Nat,n => 1n+n,Group.original(~Unit,~key,~one_byte,Unit{},rest),List.length(&2,Upper.Byte,rest),original_total(~key,rest))

def group_total(choices: +List<Groups.Choice>) -> Nat:
  Group.grouped(~Unit,~one_byte,Unit{},choices)

def choices_fit(+limit: Nat,choices: +List<Groups.Choice>,
  +fit: {Nat.is_le(group_total(choices),limit) == True{} : Bool}) ->
  Laws.ChoicesFit(limit,Groups.charged_choices(choices)):
  match choices:
    case Nil{}: Unit{}
    case Con{Groups.Choice{+column,_,+bytes},+rest}:
      +counts = Groups.count_charges(bytes)
      +length = List.length(&2,Upper.Byte,bytes)
      +grouped = Group.byte_sum(~Unit,~one_byte,Unit{},column,bytes)
      +same = Equal.trans(Nat,grouped,length,count_total(counts),byte_total(column,bytes),
        Equal.sym(Nat,count_total(counts),length,Fold.codec_roof_counted_charge_units(bytes)))
      +tail = group_total(rest)
      (charges_fit(limit,counts,A.le_left(grouped,count_total(counts),limit,same,sum_first(grouped,tail,limit,fit))),
        choices_fit(limit,rest,sum_later(grouped,tail,limit,fit)))

def Laws.codec_roof_charge_multiplicity_bound(key,bytes,limit,fit):
  +choices = Groups.choices(~key,bytes)
  +raw = Group.original(~Unit,~key,~one_byte,Unit{},bytes)
  +length = List.length(&2,Upper.Byte,bytes)
  +exact = Equal.trans(Nat,group_total(choices),raw,length,
    Group.codec_roof_groups_exact(~Unit,~key,~one_byte,Unit{},bytes),original_total(~key,bytes))
  choices_fit(limit,choices,A.le_left(length,group_total(choices),limit,Equal.sym(Nat,group_total(choices),length,exact),fit))

def kept(allowed: Bool,+bits: U32,+rest: +List<Upper.Byte>,+limit: Nat,
  fit: {Nat.is_le(List.length(&2,Upper.Byte,rest),limit) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2,Upper.Byte,Upper.keep_byte(allowed,bits,rest)),1n+limit) == True{} : Bool}:
  match allowed:
    case False{}: A.le_step(List.length(&2,Upper.Byte,rest),limit,fit)
    case True{}: fit

def options_fit(+left: Nat,+ones: U32,+zeros: U32) ->
  {Nat.is_le(List.length(&2,Upper.Byte,Upper.options(left,ones,zeros)),left) == True{} : Bool}:
  match left:
    case 0n: {==}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      kept(Upper.matches(bits,ones,zeros),bits,Upper.options(k,ones,zeros),k,options_fit(k,ones,zeros))

def Laws.codec_roof_masked_stage_option_limit(fixed,ones,zeros,plans):
  match fixed plans:
    case Nil{} _: Unit{}
    case _ Nil{}: Unit{}
    case Con{Count.Fixed{yes,no},+rest} Con{_,+later}:
      (options_fit(240n,U32.or(ones,U32.shrn(yes,12n)),U32.or(zeros,U32.shrn(no,12n))),
        Laws.codec_roof_masked_stage_option_limit(rest,ones,zeros,later))
