import Base
import ../Tetris/CodecDigits.bend as Digits
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecDigitSubtract.bend as Sub
import ./CodecDigitsLaws.bend as Value
import ./CodecWideSelectLaws.bend as Wide
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofLowerCeilingLaws.bend as Lower
import ./CodecRoofPhysicalRowLaws.bend as Physical
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row
import ./CodecRoofLowerPolynomialLaws.bend as Polynomial

# 272. Raw path bound for a relaxed roof leaf

def choices(stages: +List<Upper.Stage>) -> Nat:
  match stages:
    case Nil{}: 1n
    case Con{Upper.Stage{options,_},tail}:
      Nat.mul(List.length(&2,Upper.Byte,options),choices(tail))

def paths(stages: +List<Upper.Stage>,options: +List<Upper.Byte>) -> Nat:
  match stages:
    case Nil{}: 1n
    case Con{_,tail}: Nat.mul(List.length(&2,Upper.Byte,options),choices(tail))

def Bounded(~query: Relaxed.Query,~ceiling: Nat) -> Type:
  @+cursor: Upper.Cursor -> {Nat.is_le(Relaxed.weight(query,cursor),ceiling) == True{} : Bool}

# Guarantees: relaxed enumeration adds at most its raw path count times a uniform terminal weight bound.
# Why it matters: a masked leaf may count structurally rejected boards, so the digit capacity proof uses raw paths.
law codec_roof_relaxed_mass_bounded:
  for ~query: Relaxed.Query
  for ~ceiling: Nat
  for ~weight_ok: Bounded(~query,~ceiling)
  for +stages: +List<Upper.Stage>
  for +options: +List<Upper.Byte>
  for +cursor: Upper.Cursor
  for +reversed: +List<U32>
  for +rest: +List<Row.Entry>
  {Nat.is_le(Relaxed.mass(Relaxed.enumerate(stages,options,cursor,reversed,query,rest)),
    Nat.add(Relaxed.mass(rest),Nat.mul(paths(stages,options),ceiling))) == True{} : Bool}

# Guarantees: the relaxed population totals at most the product of its stage choices and the terminal ceiling.
# Why it matters: this gives the root bound with the production schedule and no prefix capacity premise.
law codec_roof_relaxed_population_bounded:
  for ~query: Relaxed.Query
  for ~ceiling: Nat
  for ~weight_ok: Bounded(~query,~ceiling)
  for +stages: +List<Upper.Stage>
  {Nat.is_le(Relaxed.mass(Relaxed.from_stages(query,stages)),Nat.mul(choices(stages),ceiling)) == True{} : Bool}

# Guarantees: each masked schedule contributes at most 240 raised to its input column count.
# Why it matters: this separates the native schedule width from the remaining bound on lower coefficients.
law codec_roof_masked_upper_paths_bounded:
  for +fixed: +List<Count.Fixed>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  {Nat.is_le(choices(Upper.stages(Bound.columns(fixed,ones,zeros),plans)),Nat.pow(240n,List.length(&2,Count.Fixed,fixed))) == True{} : Bool}

def raw(model: Polynomial.Polynomial,+fixed: +List<Count.Fixed>,+ones: U32,+zeros: U32,
  +plans: +List<+List<Game.Shape>>,cap: Nat,border: Frontier.Border) -> Nat:
  Relaxed.mass(Relaxed.from_stages(Relaxed.Query{model,cap,border},Upper.stages(Bound.columns(fixed,ones,zeros),plans)))

def raw_ceiling(+rows: Nat,+width: Nat) -> Nat:
  Nat.mul(Nat.pow(240n,width),Nat.mul(121n,Lower.ceiling(rows,121n,width)))

# Guarantees: the relaxed enumeration of a masked roof schedule is bounded by the binary lower-band and upper-byte budgets.
# Why it matters: the raw leaf has a bound that applies before removing nonstructural layouts.
law codec_roof_masked_assembly_count_bounded:
  for ~rows: Nat
  for ~width: Nat
  for ~fixed: +List<Count.Fixed>
  for ~valid: Physical.ValidRows(rows,fixed)
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  for +cap: Nat
  for +border: Frontier.Border
  {Nat.is_le(raw(Assembly.sizes(Assembly.assemble(rows,width,121n,fixed,Assembly.Seed{})),fixed,ones,zeros,plans,cap,border),
    raw_ceiling(rows,List.length(&2,Count.Fixed,fixed))) == True{} : Bool}

def ceiling_bits(+rows: Nat,+width: Nat) -> Nat:
  Nat.add(Nat.mul(width,8n),Nat.add(7n,Nat.mul(rows,Nat.add(7n,width))))

# Guarantees: the count ceiling fits the stated binary power without evaluating the large population.
# Why it matters: the final comparison can operate on small bit budgets before relating them to the native radix.
law codec_roof_raw_ceiling_bits:
  for +rows: Nat
  for +width: Nat
  {Nat.is_le(raw_ceiling(rows,width),Nat.pow(2n,ceiling_bits(rows,width))) == True{} : Bool}

def prefix_budget(+prefix: +List<Bool>) -> Nat:
  ceiling_bits(12n,List.length(&2,Count.Fixed,Upper.masks(10n,prefix)))

# Guarantees: the binary ceiling formula gives exponent 291 for the native full-height prefix masks.
# Why it matters: the large population theorem can stay parametric while the compiled geometry is checked as a small equality.
law codec_roof_masked_prefix_ceiling_bits:
  for +prefix: +List<Bool>
  {prefix_budget(prefix) == 291n : Nat}

# Guarantees: a normalized exact number for any native masked reference count fits row correction's eleven-limb format.
# Why it matters: the native prefix supplies the lower-row consistency proof and the small binary budget.
law codec_roof_native_masked_weight:
  for ~prefix: +List<Bool>
  for +ones: U32
  for +zeros: U32
  for +plans: +List<+List<Game.Shape>>
  for +cap: Nat
  for +border: Frontier.Border
  for +count: Nat
  for +room: Nat
  for +number: Digits.Number
  for same: {count == raw(Assembly.sizes(Assembly.assemble(12n,10n,121n,Upper.masks(10n,prefix),Assembly.Seed{})),
    Upper.masks(10n,prefix),ones,zeros,plans,cap,border) : Nat}
  for normal: Sub.Valid(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),room,number)
  for +exact: {Value.value(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),number) == count : Nat}
  Wide.Weight(Digits.radix_at(Digits.upper_quota(),Digits.lower_quota()),11n,number,count)
