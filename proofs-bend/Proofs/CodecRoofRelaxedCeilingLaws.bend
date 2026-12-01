import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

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
