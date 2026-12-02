import Base
import ../Tetris/CodecRoofBound.bend as Bound
import ../Tetris/CodecRoofCount.bend as Count
import ../Tetris/CodecRoofFrontier.bend as Frontier
import ../Tetris/CodecRoofUpper.bend as Upper
import ../Tetris/CodecRoofUpperRange.bend as Range
import ../Tetris/Game.bend as Game
import ./Arithmetic.bend as A
import ./CodecPacked.bend as Packed
import ./CodecRoofAssembliesLaws.bend as Assembly
import ./CodecRoofLowerCeilingLaws.bend as Lower
import ./CodecRoofPrefixConsistency.bend as PrefixProof
import ./CodecRoofPrefixConsistencyLaws.bend as Prefix
import ./CodecRoofRangeCeilingLaws.bend as Laws
import ./CodecRoofRangeMasks.bend as Mask
import ./CodecRoofRangeModel.bend as Model
import ./CodecRoofRelaxedCeiling.bend as CeilingProof
import ./CodecRoofRelaxedCeilingLaws.bend as Ceiling
import ./CodecRoofRelaxedPopulationLaws.bend as Relaxed
import ./CodecRoofRepresentative.bend as RepProof
import ./CodecRoofRepresentativeLaws.bend as Rep
import ./CodecWide.bend as Wide

def paths_within(column: Nat,+limit: Nat,schedule: +List<+List<Upper.Byte>>,+plans: +List<+List<Game.Shape>>) ->
  {Nat.is_le(Ceiling.choices(Upper.stages(Range.narrow(column,limit,schedule),plans)),Ceiling.choices(Upper.stages(schedule,plans))) == True{} : Bool}:
  match column schedule plans:
    case _ Nil{} _: {==}
    case _ Con{_,_} Nil{}: {==}
    case 0n Con{+choices,+tail} Con{_,later}:
      Packed.mul_right(List.length(&2,Upper.Byte,Range.below(limit,choices)),
        List.length(&2,Upper.Byte,choices),Ceiling.choices(Upper.stages(tail,later)),Mask.below_short(limit,choices))
    case 1n++k Con{choices,+tail} Con{_,+later}:
      Wide.mul_fixed(List.length(&2,Upper.Byte,choices),
        Ceiling.choices(Upper.stages(Range.narrow(k,limit,tail),later)),Ceiling.choices(Upper.stages(tail,later)),
        paths_within(k,limit,tail,later))

def bounded(~prefix: +List<Bool>,+ones: U32,+zeros: U32,+column: Nat,+limit: Nat,+cap: Nat,+plan: Frontier.Plan) ->
  {Nat.is_le(Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,Rep.border(plan)},
    Upper.stages(Model.options(prefix,ones,zeros,column,limit),Rep.checks(plan)))),Nat.pow(2n,Ceiling.prefix_budget(prefix))) == True{} : Bool}:
  +fixed = Upper.masks(10n,prefix)
  +length = List.length(&2,Count.Fixed,fixed)
  +model = Assembly.assembled_model(12n,10n,fixed)
  +border = Rep.border(plan)
  +plans = Rep.checks(plan)
  +plain = Bound.columns(fixed,ones,zeros)
  +schedule = Upper.stages(Range.narrow(column,limit,plain),plans)
  +query : Relaxed.Query = Relaxed.Query{model,cap,border}
  +lower = Nat.mul(121n,Lower.ceiling(12n,121n,length))
  +mass = Relaxed.mass(Relaxed.from_stages(query,schedule))
  +paths = Ceiling.choices(schedule)
  +original = Ceiling.choices(Upper.stages(plain,plans))
  +maximum = Nat.pow(240n,length)
  +raw = Ceiling.raw_ceiling(12n,length)
  A.le_trans(mass,raw,Nat.pow(2n,Ceiling.prefix_budget(prefix)),
    A.le_trans(mass,Nat.mul(paths,lower),raw,
      Ceiling.codec_roof_relaxed_population_bounded(~query,~lower,
        ~(cursor => CeilingProof.terminal_weight(~12n,~10n,~fixed,~Prefix.codec_roof_prefix_valid_physical_rows(10n,prefix,12n,{==}),cap,border,cursor)),schedule),
      Packed.mul_right(paths,maximum,lower,A.le_trans(paths,original,maximum,
        paths_within(column,limit,plain,plans),Ceiling.codec_roof_masked_upper_paths_bounded(fixed,ones,zeros,plans)))),
    Ceiling.codec_roof_raw_ceiling_bits(12n,length))

def count_shape(+prefix: +List<Bool>,+ones: U32,+zeros: U32,+column: Nat,+limit: Nat,+cap: Nat) ->
  {Relaxed.mass(Relaxed.from_stages(Relaxed.Query{Assembly.assembled_model(12n,10n,Upper.masks(10n,prefix)),cap,Rep.border(Frontier.compile())},
    Upper.stages(Model.options(prefix,ones,zeros,column,limit),Rep.checks(Frontier.compile())))) ==
    Model.physical(prefix,cap,Model.options(prefix,ones,zeros,column,limit)) : Nat}:
  {==}

def Laws.codec_roof_range_population_bounded(prefix,ones,zeros,column,limit,cap):
  +count = Model.physical(prefix,cap,Model.options(prefix,ones,zeros,column,limit))
  %Ceiling.codec_roof_masked_prefix_ceiling_bits(prefix) : {Nat.is_le(count,Nat.pow(2n,_)) == True{} : Bool}
  %count_shape(prefix,ones,zeros,column,limit,cap) : {Nat.is_le(_,Nat.pow(2n,Ceiling.prefix_budget(prefix))) == True{} : Bool}
  bounded(~prefix,ones,zeros,column,limit,cap,Frontier.compile())
