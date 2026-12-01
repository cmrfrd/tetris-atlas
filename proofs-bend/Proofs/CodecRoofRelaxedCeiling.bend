import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./Arithmetic.bend as A
import ./CodecCapBound.bend as Powers
import ./CodecDigitPower.bend as DigitProof
import ./CodecDigitPowerLaws.bend as Power
import ./CodecRoofPrefixConsistency.bend as PrefixProof
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecPacked.bend as Packed
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofLowerCeiling.bend as LowerProof
import ./CodecRoofLowerCeilingLaws.bend as Lower
import ./CodecRoofStageBudget.bend as Width
import ./CodecRoofPhysicalRowLaws.bend as Physical
import ./CodecRoofMergeLaws.bend as Merge
import ./CodecRoofRelaxedCeilingLaws.bend as Laws
import ./CodecRoofRelaxedPopulation.bend as RelaxedProof
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecWide.bend as Wide

def at_end(hit: Bool,layout: +List<U32>,+weight: Nat,+ceiling: Nat,+rest: +List<Row.Entry>,
  bounded: {Nat.is_le(weight,ceiling) == True{} : Bool}) ->
  {Nat.is_le(Relaxed.mass(Relaxed.record(hit,layout,weight,rest)),Nat.add(Relaxed.mass(rest),Nat.mul(1n,ceiling))) == True{} : Bool}:
  match hit layout:
    case True{} Con{_,_}:
      +prior = Relaxed.mass(rest)
      +cap = Nat.mul(1n,ceiling)
      A.le_right(Nat.add(weight,prior),Nat.add(ceiling,prior),Nat.add(prior,cap),
        Equal.trans(Nat,Nat.add(ceiling,prior),Nat.add(prior,ceiling),Nat.add(prior,cap),A.add_comm(ceiling,prior),
          Equal.cong(Nat,Nat,n => Nat.add(prior,n),ceiling,cap,Equal.sym(Nat,cap,ceiling,A.add_zero(ceiling)))),
        A.add_right(weight,ceiling,prior,bounded))
    case True{} Nil{}: Wide.le_append(Relaxed.mass(rest),Nat.mul(1n,ceiling))
    case False{} Nil{}: Wide.le_append(Relaxed.mass(rest),Nat.mul(1n,ceiling))
    case False{} Con{_,_}: Wide.le_append(Relaxed.mass(rest),Nat.mul(1n,ceiling))

def full_choices(stages: +List<Upper.Stage>) -> {Laws.paths(stages,Upper.head_options(stages)) == Laws.choices(stages) : Nat}:
  match stages:
    case Nil{}: {==}
    case Con{Upper.Stage{_,_},_}: {==}

def full_mass(+actual: Nat,+prior: Nat,+ceiling: Nat,+stages: +List<Upper.Stage>,
  within: {Nat.is_le(actual,Nat.add(prior,Nat.mul(Laws.paths(stages,Upper.head_options(stages)),ceiling))) == True{} : Bool}) ->
  {Nat.is_le(actual,Nat.add(prior,Nat.mul(Laws.choices(stages),ceiling))) == True{} : Bool}:
  %full_choices(stages) : {Nat.is_le(actual,Nat.add(prior,Nat.mul(_,ceiling))) == True{} : Bool}
  within

def visit_bound(denied: Bool,+siblings: +List<Row.Entry>,+limit: Nat,-descend: +List<Row.Entry> -> +List<Row.Entry>,
  checked: {Nat.is_le(Relaxed.mass(descend(siblings)),Nat.add(Relaxed.mass(siblings),limit)) == True{} : Bool}) ->
  {Nat.is_le(Relaxed.mass(Relaxed.visit(denied,siblings,descend)),Nat.add(Relaxed.mass(siblings),limit)) == True{} : Bool}:
  match denied:
    case True{}: Wide.le_append(Relaxed.mass(siblings),limit)
    case False{}: checked

def combined(+end: Nat,+prior: Nat,+siblings: Nat,+tail: Nat,+ways: Nat,+ceiling: Nat,
  sibling_ok: {Nat.is_le(siblings,Nat.add(prior,Nat.mul(ways,ceiling))) == True{} : Bool},
  branch_ok: {Nat.is_le(end,Nat.add(siblings,Nat.mul(tail,ceiling))) == True{} : Bool}) ->
  {Nat.is_le(end,Nat.add(prior,Nat.mul(Nat.add(tail,ways),ceiling))) == True{} : Bool}:
  +a = Nat.mul(tail,ceiling)
  +b = Nat.mul(ways,ceiling)
  +before = Nat.add(Nat.add(prior,b),a)
  +after = Nat.add(prior,Nat.mul(Nat.add(tail,ways),ceiling))
  A.le_right(end,before,after,
    Equal.trans(Nat,before,Nat.add(prior,Nat.add(b,a)),after,A.add_assoc(prior,b,a),
      Equal.cong(Nat,Nat,n => Nat.add(prior,n),Nat.add(b,a),Nat.mul(Nat.add(tail,ways),ceiling),
        Equal.trans(Nat,Nat.add(b,a),Nat.add(a,b),Nat.mul(Nat.add(tail,ways),ceiling),A.add_comm(b,a),
          Equal.sym(Nat,Nat.mul(Nat.add(tail,ways),ceiling),Nat.add(a,b),Wide.mul_left_sum(tail,ways,ceiling))))),
    A.le_trans(end,Nat.add(siblings,a),before,branch_ok,A.add_right(siblings,Nat.add(prior,b),a,sibling_ok)))

def Laws.codec_roof_relaxed_mass_bounded(query,ceiling,weight_ok,stages,options,cursor,reversed,rest):
  match stages options:
    case Nil{} _:
      at_end(Merge.roof_only(cursor,Relaxed.border(query)),List.reverse(&2,U32,reversed),Relaxed.weight(query,cursor),ceiling,rest,weight_ok(cursor))
    case Con{_,_} Nil{}: Wide.le_append(Relaxed.mass(rest),0n)
    case Con{Upper.Stage{+all,+shapes},+tail} Con{Upper.Byte{+bits,+holes,+cells},+later}:
      +head : Upper.Byte = Upper.Byte{bits,holes,cells}
      +here : +List<Upper.Stage> = Con{Upper.Stage{all,shapes},tail}
      +remaining = Relaxed.enumerate(here,later,cursor,reversed,query,rest)
      +next = Upper.join(cursor,head)
      +history : +List<U32> = Con{bits,reversed}
      +target = Upper.head_options(tail)
      +blocked = Relaxed.blocked(query,cursor,head,shapes)
      +finish = Relaxed.visit(blocked,remaining,
        more => Relaxed.enumerate(tail,target,next,history,query,more))
      +count = Laws.choices(tail)
      combined(Relaxed.mass(finish),Relaxed.mass(rest),Relaxed.mass(remaining),count,Laws.paths(here,later),ceiling,
        Laws.codec_roof_relaxed_mass_bounded(~query,~ceiling,~weight_ok,here,later,cursor,reversed,rest),
        visit_bound(blocked,remaining,Nat.mul(count,ceiling),
          more => Relaxed.enumerate(tail,target,next,history,query,more),
          full_mass(Relaxed.mass(Relaxed.enumerate(tail,target,next,history,query,remaining)),
            Relaxed.mass(remaining),ceiling,tail,
            Laws.codec_roof_relaxed_mass_bounded(~query,~ceiling,~weight_ok,tail,target,next,history,remaining))))

def Laws.codec_roof_relaxed_population_bounded(query,ceiling,weight_ok,stages):
  full_mass(Relaxed.mass(Relaxed.from_stages(query,stages)),0n,ceiling,stages,
    Laws.codec_roof_relaxed_mass_bounded(~query,~ceiling,~weight_ok,stages,Upper.head_options(stages),Upper.initial(),[],[]))

def kept_bounded(allowed: Bool,bits: U32,+rest: +List<Upper.Byte>,+limit: Nat,
  known: {Nat.is_le(List.length(&2,Upper.Byte,rest),limit) == True{} : Bool}) ->
  {Nat.is_le(List.length(&2,Upper.Byte,Upper.keep_byte(allowed,bits,rest)),1n+limit) == True{} : Bool}:
  match allowed:
    case False{}: A.le_step(List.length(&2,Upper.Byte,rest),limit,known)
    case True{}: known

def options_bounded(left: Nat,+yes: U32,+no: U32) ->
  {Nat.is_le(List.length(&2,Upper.Byte,Upper.options(left,yes,no)),left) == True{} : Bool}:
  match left:
    case 0n: {==}
    case 1n++k:
      +bits = U32.from_nat(16n+k)
      kept_bounded(Upper.matches(bits,yes,no),bits,Upper.options(k,yes,no),k,options_bounded(k,yes,no))

def Laws.codec_roof_masked_upper_paths_bounded(fixed,ones,zeros,plans):
  match fixed plans:
    case Nil{} _: {==}
    case Con{_,+rest} Nil{}:
      Wide.pow_exponent(0n,1n+List.length(&2,Count.Fixed,rest),240n,{==},{==})
    case Con{Count.Fixed{ones_above,zeros_above},+rest} Con{_,+more}:
      +yes = U32.or(ones,U32.shrn(ones_above,12n))
      +no = U32.or(zeros,U32.shrn(zeros_above,12n))
      +n = List.length(&2,Upper.Byte,Upper.options(240n,yes,no))
      +later = Laws.choices(Upper.stages(Bound.columns(rest,ones,zeros),more))
      +limit = Nat.pow(240n,List.length(&2,Count.Fixed,rest))
      A.le_trans(Nat.mul(n,later),Nat.mul(240n,later),Nat.mul(240n,limit),
        Packed.mul_right(n,240n,later,options_bounded(240n,yes,no)),
        Wide.mul_fixed(240n,later,limit,Laws.codec_roof_masked_upper_paths_bounded(rest,ones,zeros,more)))

def terminal_weight(~rows: Nat,~width: Nat,~fixed: +List<Count.Fixed>,~valid: Physical.ValidRows(rows,fixed),
  +cap: Nat,+border: Frontier.Border,cursor: Upper.Cursor) ->
  {Nat.is_le(Relaxed.weight(Relaxed.Query{Assembly.sizes(Assembly.assemble(rows,width,121n,fixed,Assembly.Seed{})),cap,border},cursor),
    Nat.mul(121n,Lower.ceiling(rows,121n,List.length(&2,Count.Fixed,fixed)))) == True{} : Bool}:
  Upper.Cursor{_,_,_,_,holes,cells} = cursor
  Lower.codec_roof_assembly_weight_bounded(~rows,~width,~120n,~fixed,~valid,holes,cells,cap,2n)

def Laws.codec_roof_masked_assembly_count_bounded(rows,width,fixed,valid,ones,zeros,plans,cap,border):
  +schedule = Upper.stages(Bound.columns(fixed,ones,zeros),plans)
  +query : Relaxed.Query = Relaxed.Query{Assembly.sizes(Assembly.assemble(rows,width,121n,fixed,Assembly.Seed{})),cap,border}
  +length = List.length(&2,Count.Fixed,fixed)
  +lower_limit = Nat.mul(121n,Lower.ceiling(rows,121n,length))
  +upper_paths = Laws.choices(schedule)
  +population = Relaxed.mass(Relaxed.from_stages(query,schedule))
  A.le_trans(population,Nat.mul(upper_paths,lower_limit),Laws.raw_ceiling(rows,length),
    Laws.codec_roof_relaxed_population_bounded(~query,~lower_limit,~(cursor => terminal_weight(~rows,~width,~fixed,~valid,cap,border,cursor)),schedule),
    Packed.mul_right(upper_paths,Nat.pow(240n,length),lower_limit,
      Laws.codec_roof_masked_upper_paths_bounded(fixed,ones,zeros,plans)))

def product_bits(+a: Nat,+b: Nat,+lo: Nat,+hi: Nat,
  a_ok: {Nat.is_le(a,Nat.pow(2n,lo)) == True{} : Bool},b_ok: {Nat.is_le(b,Nat.pow(2n,hi)) == True{} : Bool}) ->
  {Nat.is_le(Nat.mul(a,b),Nat.pow(2n,Nat.add(lo,hi))) == True{} : Bool}:
  +p = Nat.pow(2n,lo)
  +q = Nat.pow(2n,hi)
  +out = Nat.pow(2n,Nat.add(lo,hi))
  A.le_right(Nat.mul(a,b),Nat.mul(p,q),out,
    Equal.sym(Nat,out,Nat.mul(p,q),Powers.power_add(lo,hi,2n)),Powers.product_le(a,b,p,q,a_ok,b_ok))

def power_bits(+count: Nat,+bound: Nat,+bits: Nat,known: {Nat.is_le(bound,Nat.pow(2n,bits)) == True{} : Bool}) ->
  {Nat.is_le(Nat.pow(bound,count),Nat.pow(2n,Nat.mul(count,bits))) == True{} : Bool}:
  A.le_right(Nat.pow(bound,count),Nat.pow(Nat.pow(2n,bits),count),Nat.pow(2n,Nat.mul(count,bits)),
    Powers.power_twice(count,bits,2n),Wide.pow_base(count,bound,Nat.pow(2n,bits),known))

def Laws.codec_roof_raw_ceiling_bits(rows,width):
  +upper = Nat.pow(240n,width)
  +lower = Lower.ceiling(rows,121n,width)
  +step = Nat.mul(121n,Nat.pow(2n,width))
  +row_bits : Nat = 7n+width
  +lower_bits = Nat.mul(rows,row_bits)
  +step_ok = product_bits(121n,Nat.pow(2n,width),7n,width,{==},A.le_refl(Nat.pow(2n,width)))
  product_bits(upper,Nat.mul(121n,lower),Nat.mul(width,8n),7n+lower_bits,
    power_bits(width,240n,8n,{==}),product_bits(121n,lower,7n,lower_bits,{==},power_bits(rows,step,row_bits,step_ok)))

def Laws.codec_roof_masked_prefix_ceiling_bits(prefix):
  Equal.cong(Nat,Nat,n => Laws.ceiling_bits(12n,n),List.length(&2,Count.Fixed,Upper.masks(10n,prefix)),10n,Width.masks_length(10n,prefix))

def count_bound(~rows: Nat,~width: Nat,~fixed: +List<Count.Fixed>,~valid: Physical.ValidRows(rows,fixed),
  +ones: U32,+zeros: U32,+plans: +List<+List<Game.Shape>>,+cap: Nat,+border: Frontier.Border,+count: Nat,
  same: {count == Laws.raw(Assembly.sizes(Assembly.assemble(rows,width,121n,fixed,Assembly.Seed{})),fixed,ones,zeros,plans,cap,border) : Nat}) ->
  {Nat.is_le(count,Nat.pow(2n,Laws.ceiling_bits(rows,List.length(&2,Count.Fixed,fixed)))) == True{} : Bool}:
  +length = List.length(&2,Count.Fixed,fixed)
  +assembly = Assembly.sizes(Assembly.assemble(rows,width,121n,fixed,Assembly.Seed{}))
  +population = Laws.raw(assembly,fixed,ones,zeros,plans,cap,border)
  +binary = Nat.pow(2n,Laws.ceiling_bits(rows,length))
  A.le_left(population,count,binary,Equal.sym(Nat,count,population,same),
    A.le_trans(population,Laws.raw_ceiling(rows,length),binary,
      Laws.codec_roof_masked_assembly_count_bounded(~rows,~width,~fixed,~valid,ones,zeros,plans,cap,border),
      Laws.codec_roof_raw_ceiling_bits(rows,length)))

def transfer_bits(+count: Nat,+earlier: Nat,+later: Nat,bits: {earlier == later : Nat},
  bounded: {Nat.is_le(count,Nat.pow(2n,earlier)) == True{} : Bool}) ->
  {Nat.is_le(count,Nat.pow(2n,later)) == True{} : Bool}:
  %bits : {Nat.is_le(count,Nat.pow(2n,_)) == True{} : Bool}
  bounded

def native_prefix_bound(~prefix: +List<Bool>,~valid: Physical.ValidRows(12n,Upper.masks(10n,prefix)),
  +ones: U32,+zeros: U32,+plans: +List<+List<Game.Shape>>,+cap: Nat,+border: Frontier.Border,+count: Nat,
  same: {count == Laws.raw(Assembly.sizes(Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{})),
    Upper.masks(10n,prefix),ones,zeros,plans,cap,border) : Nat}) ->
  {Nat.is_le(count,Nat.pow(2n,291n)) == True{} : Bool}:
  transfer_bits(count,Laws.prefix_budget(prefix),291n,Laws.codec_roof_masked_prefix_ceiling_bits(prefix),
    count_bound(~12n,~10n,~Upper.masks(10n,prefix),~valid,ones,zeros,plans,cap,border,count,same))

def Laws.codec_roof_native_masked_weight(prefix,ones,zeros,plans,cap,border,count,room,number,same,normal,exact):
  Power.codec_roof_native_leaf_digits_fit(room,number,count,normal,exact,
    native_prefix_bound(~prefix,~Prefix.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),
      ones,zeros,plans,cap,border,count,same))
