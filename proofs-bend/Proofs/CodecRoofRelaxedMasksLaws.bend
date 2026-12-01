import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/Game.bend as Game
import ../Tetris/CodecRoofUpper.bend as Upper
import ./CodecRoofPrefixLaws.bend as Prefix
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRowPartitionLaws.bend as Row

# 257. Physical restriction of relaxed roof layouts

def fits(+ones: U32,+zeros: U32,entry: Row.Entry) -> Bool:
  Row.Entry{head,tail,_} = entry
  Row.fits(Con{head,tail},ones,zeros)

def select(+ones: U32,+zeros: U32,items: +List<Row.Entry>) -> +List<Row.Entry>:
  match items:
    case Nil{}: []
    case Con{+head,tail}: List.filter.put(Row.Entry,head,select(ones,zeros,tail),fits(ones,zeros,head))

def stages(+ones: U32,+zeros: U32,source: +List<Upper.Stage>) -> +List<Upper.Stage>:
  match source:
    case Nil{}: []
    case Con{Upper.Stage{options,shapes},tail}:
      Con{Upper.Stage{Prefix.refine(ones,zeros,options),shapes},stages(ones,zeros,tail)}

# Guarantees: the actual forced-row option schedule enumerates exactly the filtered physical population, in the same order and with the same weights.
# Why it matters: changing forced rows only restricts upper layouts; the lower layout contribution is unchanged.
law codec_roof_relaxed_masked_population:
  for +fixed: +List<Count.Fixed>
  for +shapes: +List<+List<Game.Shape>>
  for +query: Relaxed.Query
  for +ones: U32
  for +zeros: U32
  {Relaxed.from_stages(query,Upper.stages(Bound.columns(fixed,ones,zeros),shapes)) ==
    select(ones,zeros,Relaxed.from_stages(query,Upper.stages(Upper.columns(fixed),shapes))) : +List<Row.Entry>}

def mass(items: +List<Row.Entry>) -> Nat:
  match items:
    case Nil{}: 0n
    case Con{Row.Entry{_,_,weight},tail}: Nat.add(weight,mass(tail))

# Guarantees: totaling the actual forced-row schedule gives the leaf count required by recursive correction.
# Why it matters: native counting need only implement the weighted enumeration for its own masked schedule.
law codec_roof_relaxed_masked_mass:
  for +fixed: +List<Count.Fixed>
  for +shapes: +List<+List<Game.Shape>>
  for +query: Relaxed.Query
  for +ones: U32
  for +zeros: U32
  {mass(Relaxed.from_stages(query,Upper.stages(Bound.columns(fixed,ones,zeros),shapes))) ==
    Row.count(0n,ones,zeros,Relaxed.from_stages(query,Upper.stages(Upper.columns(fixed),shapes))) : Nat}
